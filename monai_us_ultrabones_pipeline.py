"""
Script complet segmentation échographique 2D (UltraBones100k) — CPU-friendly MONAI pipeline

Patché : corrections pour interpolation des labels, diagnostics de ratio positifs,
option TverskyLoss, logging des logits et threshold configurable.

Auteur : Inspiré des standards MONAI, PyTorch, SOTA segmentation médicale, benchmarks Kaggle, publications Nature/IEEE.
"""

import os
import glob
import random
import argparse
import psutil
from datetime import datetime
import time
import json

import numpy as np
import torch
# Limit CPU threads for stability on laptops
try:
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
except Exception:
    pass
import torch.nn as nn
from torch.utils.data import DataLoader
from PIL import Image
import wandb

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import gc

from monai.config import print_config
from monai.data import Dataset, CacheDataset, list_data_collate
from monai.transforms import (
    LoadImaged, EnsureChannelFirstD, Resized, ResizeWithPadOrCropd, ScaleIntensityd, EnsureTyped,
    RandGaussianSmoothd, RandFlipd, RandHistogramShiftd, RandZoomd,
    RandCoarseDropoutd, RandGaussianNoised, RandGibbsNoised, LambdaD,
    RandAdjustContrastd, AsDiscrete, Activations, Compose
)
from monai.metrics import DiceMetric, MeanIoU
from monai.networks.nets import UNet, AttentionUnet
from monai.losses import DiceLoss, TverskyLoss, DiceCELoss 
from monai.utils import set_determinism

##############################
# Bloc 1 — Chargement et vérification du dataset
##############################

def collect_image_label_pairs(root_dir, max_samples=None):
    """
    Exploration récursive limitée du dossier UltraBones.
    - Collecte seulement le nombre nécessaire de paires (image, label)
    - Évite de parcourir tout le dataset quand on veut seulement quelques échantillons
    """
    pairs = []
    
    # Parcours intelligent qui s'arrête quand on a assez d'échantillons
    specimen_dirs = sorted(glob.glob(os.path.join(root_dir, "specimen*")))
    
    for specimen_dir in specimen_dirs:
        if max_samples and len(pairs) >= max_samples:
            break
            
        record_dirs = sorted(glob.glob(os.path.join(specimen_dir, "record*")))
        for record_dir in record_dirs:
            if max_samples and len(pairs) >= max_samples:
                break
                
            img_dir = os.path.join(record_dir, "UltrasoundImages")
            lbl_dir = os.path.join(record_dir, "Labels")
            
            if not os.path.exists(img_dir) or not os.path.exists(lbl_dir):
                continue
                
            # Lister et trier les images pour une sélection reproductible
            img_files = sorted(glob.glob(os.path.join(img_dir, "*.png")))
            
            for img_path in img_files:
                if max_samples and len(pairs) >= max_samples:
                    break
                    
                base_name = os.path.basename(img_path).replace(".png", "")
                label_path = os.path.join(lbl_dir, f"{base_name}_label.png")
                
                if os.path.exists(label_path):
                    try:
                        # Vérification rapide de l'intégrité des fichiers
                        Image.open(img_path).verify()
                        Image.open(label_path).verify()
                        
                        if Image.open(img_path).size != Image.open(label_path).size:
                            print(f"Warning: Image/label size mismatch: {img_path}, {label_path}")
                            continue
                            
                        pairs.append({"image": img_path, "label": label_path})
                        
                    except Exception as e:
                        print(f"Warning: Skipped corrupted or unreadable file pair: {img_path}, {label_path}. Error: {e}")
    
    print(f"Collected {len(pairs)} valid image-label pairs")
    return pairs

##############################
# Bloc 2 — Préparation des datasets et transformations
##############################

def count_positive_samples(pairs):
    count = 0
    for p in pairs:
        try:
            if np.any(np.array(Image.open(p['label']))) > 0:
                count += 1
        except:
            continue
    return count


class CenteredPatchCrop:
    def __init__(self, keys, patch_size=(128,128)):
        self.keys = keys
        self.patch_size = patch_size

    def __call__(self, data):
        label_np = np.array(data['label'])[0] if len(np.array(data['label']).shape)==3 else np.array(data['label'])
        pos = np.argwhere(label_np > 0.5)
        if len(pos) == 0:
            # centre global si pas de structure
            cy, cx = label_np.shape[0]//2, label_np.shape[1]//2
        else:
            cy, cx = pos.mean(axis=0).astype(int)
        ph, pw = self.patch_size
        ih, iw = label_np.shape
        sy = max(0, min(cy - ph // 2, ih - ph))
        sx = max(0, min(cx - pw // 2, iw - pw))
        for k in self.keys:
            arr = np.array(data[k])[0] if len(np.array(data[k]).shape)==3 else np.array(data[k])
            arr_crop = arr[sy:sy+ph, sx:sx+pw]
            arr_crop = arr_crop[np.newaxis, ...]
            data[k] = torch.tensor(arr_crop, dtype=torch.float32)
        return data

def build_real_datasets(root_dir, train_n=400, val_n=80, seed=42, target_size=(256,256)):
    """
    Prépare les datasets MONAI pour l'entraînement et la validation.
    - train_n/val_n : nombre d'exemples pour chaque split (optimisé RAM/CPU)
    - seed : reproductibilité
    - Transformations : augmentation légère pour robustesse, normalisation, conversion torch.Tensor (CPU)
    PATCHED: Utilisation de Resized pour garantir nearest interpolation sur labels.
    """
    # Calcul du total nécessaire + buffer de 20% pour la stratification
    total_needed = train_n + val_n
    buffer_size = int(total_needed * 1.2)  # 20% de buffer pour avoir choix
    
    # Collecte SEULEMENT le nombre nécessaire d'échantillons
    all_pairs = collect_image_label_pairs(root_dir, max_samples=buffer_size)
    
    if len(all_pairs) < total_needed:
        print(f"Warning: Only found {len(all_pairs)} pairs, but requested {total_needed}")
        # Ajustement dynamique
        train_n = min(train_n, len(all_pairs) * 3 // 4)
        val_n = min(val_n, len(all_pairs) - train_n)
        total_needed = train_n + val_n
    
    # Séparation des échantillons avec et sans annotations
    positive_pairs = []
    negative_pairs = []
    
    for pair in all_pairs:
        try:
            label_array = np.array(Image.open(pair["label"]))
            if np.any(label_array > 0):
                positive_pairs.append(pair)
            else:
                negative_pairs.append(pair)
        except Exception as e:
            print(f"Warning: Could not check {pair['label']}: {e}")
            continue
    
    print(f"Positive samples: {len(positive_pairs)}, Negative samples: {len(negative_pairs)}")
    
    if len(positive_pairs) == 0:
        raise ValueError("Aucun échantillon avec annotations trouvé! Vérifiez vos données.")
    
    # Mélange et sélection stratifiée
    random.seed(seed)
    random.shuffle(positive_pairs)
    random.shuffle(negative_pairs)

    # Garantir au moins 20% d'échantillons positifs dans chaque split
    val_positive = min(max(1, len(positive_pairs) // 5), val_n // 2)
    val_negative = max(0, val_n - val_positive)
    
    train_positive = max(0, len(positive_pairs) - val_positive)
    train_negative = max(0, len(negative_pairs) - val_negative)
    
    train_pairs = (positive_pairs[val_positive:val_positive + train_positive] + 
                  negative_pairs[val_negative:val_negative + train_negative])
    val_pairs = (positive_pairs[:val_positive] + 
                negative_pairs[:val_negative])
    
    # Limitation si nécessaire
    train_pairs = train_pairs[:train_n]
    val_pairs = val_pairs[:val_n]
    
    train_positive_count = count_positive_samples(train_pairs)
    val_positive_count = count_positive_samples(val_pairs)
    
    print(f"Train set: {len(train_pairs)} samples ({train_positive_count} positive)")
    print(f"Val set: {len(val_pairs)} samples ({val_positive_count} positive)")

    if len(train_pairs) == 0 or len(val_pairs) == 0:
        raise RuntimeError(
            "Aucun échantillon valide trouvé dans le dossier spécifié. "
            "Vérifiez la structure du dataset, les permissions, et la présence des fichiers .png/.png_label."
        )

    # ... les transformations pour tester la performance
    # PATCHED: use Resized to specify interpolation for image and label separately
    train_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstD(keys=["image", "label"]),
        CenteredPatchCrop(keys=["image", "label"], patch_size=(128,128)),
        # Resized supports mode arg which can be tuple (image_mode, label_mode)
        Resized(keys=["image","label"], spatial_size=target_size, mode=("bilinear","nearest")),
        ScaleIntensityd(keys=["image"]),
        ScaleIntensityd(keys=["label"], minv=0, maxv=1),
        
        # Augmentations SPECIFIQUES pour segmentation osseuse
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        RandAdjustContrastd(keys=["image"], prob=0.3, gamma=(0.7, 1.3)),
        RandGaussianSmoothd(keys=["image"], sigma_x=(0.25, 1.0), prob=0.2),
        
        # AUGMENTATION CRITIQUE : Zoom ciblé sur les régions d'intérêt
        RandZoomd(keys=["image"], prob=0.3, min_zoom=0.8, max_zoom=1.2, 
            mode="bilinear", keep_size=True),
        
        # Régularisation par masquage de régions
        RandCoarseDropoutd(
            keys=["image"], holes=8, spatial_size=16,
            prob=0.5, max_holes=10, max_spatial_size=32
        ),

        LambdaD(keys=["label"], func=lambda x: (x > 0.5).float()),

        EnsureTyped(keys=["image", "label"], device="cpu"),
    ])

    val_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstD(keys=["image", "label"]),
        CenteredPatchCrop(keys=["image", "label"], patch_size=(128,128)),
        Resized(keys=["image","label"], spatial_size=target_size, mode=("bilinear","nearest")),
        ScaleIntensityd(keys=["image"]),
        ScaleIntensityd(keys=["label"], minv=0, maxv=1), 
        LambdaD(keys=["label"], func=lambda x: (x > 0.5).float()),
        EnsureTyped(keys=["image", "label"], device="cpu"),
    ])

    train_ds = CacheDataset(
        data=train_pairs, 
        transform=train_transforms,
        cache_rate=0.5, # Cache 50% des données en mémoire
    )
    val_ds = Dataset(data=val_pairs, transform=val_transforms)
    return train_ds, val_ds, train_pairs, val_pairs

##############################
# Bloc 3 — DataLoader CPU-Friendly
##############################

def build_loaders(train_ds, val_ds, batch_size=4, num_workers=0):
    """
    Crée les DataLoader PyTorch/MONAI.
    - batch_size faible pour limiter la RAM
    - num_workers = 0 sur Windows (stabilité)
    """
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, collate_fn=list_data_collate, pin_memory=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=num_workers, collate_fn=list_data_collate, pin_memory=False
    )
    return train_loader, val_loader

##############################
# Bloc y — Debug DataLoader
##############################

def debug_data_loader(loader, name="train", max_batches=2):
    """Affiche des statistiques sur les données chargées - pour débogage seulement"""
    print(f"=== DEBUG {name} LOADER ===")
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        print(f"{name} batch {i}:")
        print(f"  Images - shape: {batch['image'].shape}")
        print(f"  Images - min: {batch['image'].min().item():.3f}, max: {batch['image'].max().item():.3f}, mean: {batch['image'].mean().item():.3f}")
        print(f"  Labels - min: {batch['label'].min().item():.3f}, max: {batch['label'].max().item():.3f}, mean: {batch['label'].mean().item():.6f}")
        print(f"  Labels unique values: {torch.unique(batch['label'])}")
        print()


##############################
# Bloc 4 — Définition des architectures
##############################

class SeparableConv2d(nn.Module):
    """
    Convolution séparable MobileNet-style : pour accélérer et réduire la RAM.
    """
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size=kernel_size, stride=stride,
                                   padding=padding, groups=in_ch, bias=bias)
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=bias)
        # PATCHED: set track_running_stats False to reduce ONNX train warning potential
        self.bn = nn.InstanceNorm2d(out_ch, affine=True, track_running_stats=False)
        self.act = nn.PReLU(out_ch)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class MobileUNet2D(nn.Module):
    """
    MobileUNet2D : U-Net légère pour CPU, bonne performance sur petits datasets.
    """
    def __init__(self, in_channels=1, out_channels=1, base_channels=8, depth=4):
        super().__init__()
        self.depth = depth
        enc_channels = [base_channels * (2 ** i) for i in range(depth)]
        bottleneck_ch = base_channels * (2 ** depth)

        self.enc_blocks = nn.ModuleList()
        ch_in = in_channels
        for ch_out in enc_channels:
            block = nn.Sequential(
                SeparableConv2d(ch_in, ch_out, 3, 1, 1),
                SeparableConv2d(ch_out, ch_out, 3, 1, 1),
            )
            self.enc_blocks.append(block)
            ch_in = ch_out

        self.downs = nn.ModuleList([
            SeparableConv2d(c, c, 3, 2, 1) for c in enc_channels
        ])
        self.bottleneck = nn.Sequential(
            SeparableConv2d(enc_channels[-1], bottleneck_ch, 3, 1, 1),
            SeparableConv2d(bottleneck_ch, bottleneck_ch, 3, 1, 1),
        )
        self.up_convs = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        ch = bottleneck_ch
        for skip_ch in reversed(enc_channels):
            self.up_convs.append(nn.ConvTranspose2d(ch, skip_ch, kernel_size=2, stride=2))
            self.dec_blocks.append(nn.Sequential(
                SeparableConv2d(skip_ch + skip_ch, skip_ch, 3, 1, 1),
                SeparableConv2d(skip_ch, skip_ch, 3, 1, 1),
            ))
            ch = skip_ch
        self.final_conv = nn.Conv2d(enc_channels[0], out_channels, kernel_size=1)

    def forward(self, x):
        skips = []
        out = x
        for i, blk in enumerate(self.enc_blocks):
            out = blk(out)
            skips.append(out)
            out = self.downs[i](out)
        out = self.bottleneck(out)
        for i, up in enumerate(self.up_convs):
            out = up(out)
            skip = skips[-(i + 1)]
            if skip.shape[-2:] != out.shape[-2:]:
                sy, sx = skip.shape[-2:]
                oy, ox = out.shape[-2:]
                by = (sy - oy) // 2; bx = (sx - ox) // 2
                skip = skip[..., by:by+oy, bx:bx+ox]
            out = torch.cat([out, skip], dim=1)
            out = self.dec_blocks[i](out)
        return self.final_conv(out)

def build_model(arch_name: str, in_channels=1, out_channels=1):
    """
    Sélectionne et instancie le modèle. 
    On peut choisir UNet, AttentionUnet2D, ou MobileUNet2D selon RAM/CPU.
    """
    arch_name = arch_name.strip()
    if arch_name == "UNet":
        model = UNet(
            spatial_dims=2,
            in_channels=in_channels,
            out_channels=out_channels,
            channels=(8,16,32,64),
            strides=(2,2,2),
            num_res_units=1,
            act="PRELU",
            norm="INSTANCE",
        )
    elif arch_name == "AttentionUnet2D":
        model = AttentionUnet(
            spatial_dims=2,
            in_channels=in_channels,
            out_channels=out_channels,
            channels=(8,16,32,64),
            strides=(2,2,2),
        )
    elif arch_name == "MobileUNet2D":
        model = MobileUNet2D(in_channels=in_channels, out_channels=out_channels,
                              base_channels=8, depth=4)
    else:
        raise ValueError("Unknown architecture: %s. Choose: UNet, AttentionUnet2D, MobileUNet2D" % arch_name)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Architecture: {arch_name}, Parameters: {total_params:,}")
    return model

##############################
# Bloc 5 — Boucles d'entraînement et validation
##############################

def train_one_epoch(model, loader, optimizer, loss_fn, device):
    """
    Boucle d'entraînement sur une époque.
    - Calcule la loss (Dice) et applique la rétropropagation.
    """
    model.train()
    epoch_loss = 0.0
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    return epoch_loss / max(1, len(loader))

def validate(model, loader, device, binarize_thr=0.5):
    """
    Boucle de validation (Dice score moyen).
    - Binarisation via AsDiscrete (seuil configurable)
    - Stocke les panels pour la visualisation
    - PATCHED: collecte statistiques des logits/sigmoids pour diagnostic
    """
    model.eval()
    dice_metric = DiceMetric(include_background=False, reduction="mean")
    post = Compose([Activations(sigmoid=True), AsDiscrete(threshold=binarize_thr)])
    preds_cache = []
    stats_logits = []
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            logits = model(images)
            sig = torch.sigmoid(logits)
            preds = post(logits)
            dice_metric(y_pred=preds, y=labels)
            preds_cache.append((images.cpu(), labels.cpu(), preds.cpu()))
            # collect logits stats for diagnostics
            stats_logits.append({
                "mean_sigmoid": float(sig.mean().cpu().item()),
                "max_sigmoid": float(sig.max().cpu().item()),
                "min_sigmoid": float(sig.min().cpu().item()),
                "std_sigmoid": float(sig.std().cpu().item())
            })
    mean_dice = dice_metric.aggregate().item()
    dice_metric.reset()
    return mean_dice, preds_cache, stats_logits

##############################
# Bloc z — Validation Etendue
##############################

def extended_validate(model, loader, device, binarize_thr=0.5):
    """
    Validation avec métriques supplémentaires pour diagnostic.
    PATCHED: renvoie aussi stats_logits (liste)
    """
    model.eval()
    dice_metric = DiceMetric(include_background=False, reduction="mean")
    iou_metric = MeanIoU(include_background=False, reduction="mean")
    post = Compose([Activations(sigmoid=True), AsDiscrete(threshold=binarize_thr)])
    
    all_metrics = []
    preds_cache = []
    stats_logits = []
    
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            logits = model(images)
            sig = torch.sigmoid(logits)
            preds = post(logits)
            
            # Calcul des métriques de base
            dice_metric(y_pred=preds, y=labels)
            iou_metric(y_pred=preds, y=labels)
            
            # Métriques supplémentaires
            pred_binary = (preds > 0.5).float()
            target_binary = (labels > 0.5).float()
            
            tp = (pred_binary * target_binary).sum()
            fp = (pred_binary * (1 - target_binary)).sum()
            fn = ((1 - pred_binary) * target_binary).sum()
            
            precision = tp / (tp + fp + 1e-7)
            recall = tp / (tp + fn + 1e-7)
            
            # Stocker les métriques pour ce batch
            batch_metrics = {
                'dice': dice_metric.aggregate().item(),
                'iou': iou_metric.aggregate().item(),
                'precision': precision.item(),
                'recall': recall.item(),
                'tp': tp.item(),
                'fp': fp.item(),
                'fn': fn.item()
            }
            all_metrics.append(batch_metrics)
            
            # Reset pour le prochain batch
            dice_metric.reset()
            iou_metric.reset()
            
            # Cache pour visualisation
            preds_cache.append((images.cpu(), labels.cpu(), preds.cpu()))
            
            # Collect logits stats for diagnostics
            stats_logits.append({
                "mean_sigmoid": float(sig.mean().cpu().item()),
                "max_sigmoid": float(sig.max().cpu().item()),
                "min_sigmoid": float(sig.min().cpu().item()),
                "std_sigmoid": float(sig.std().cpu().item())
            })
    
    # Agrégation des métriques
    if len(all_metrics) == 0:
        raise RuntimeError("No validation batches processed.")
    avg_metrics = {k: np.mean([m[k] for m in all_metrics]) for k in all_metrics[0].keys()}
    
    return avg_metrics, preds_cache, stats_logits

def benchmark_inference_time(model, loader, device, num_runs=10):
    """
    Mesure le temps d'inférence moyen par image
    """
    model.eval()
    inference_times = []
    
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= num_runs:
                break
                
            images = batch["image"].to(device)
            
            # Warmup
            if i == 0:
                for _ in range(3):
                    _ = model(images)
            
            # Mesure précise
            start_time = time.time()
            _ = model(images)
            torch.cuda.synchronize() if device.type == 'cuda' else None
            inference_time = time.time() - start_time
            
            inference_times.append(inference_time)
    
    return {
        "mean_inference_time_per_image_seconds": float(np.mean(inference_times)),
        "std_inference_time_seconds": float(np.std(inference_times)),
        "fps": float(1 / np.mean(inference_times)) if np.mean(inference_times) > 0 else 0,
        "num_test_runs": len(inference_times)
    }

def save_val_panels(preds_cache, out_dir, epoch, max_samples=3):
    """
    Sauvegarde les panels (images, labels, prédictions) en PNG pour suivi qualitatif.
    """
    os.makedirs(out_dir, exist_ok=True)
    k = min(max_samples, len(preds_cache))
    saved_paths = []
    for i in range(k):
        img_t, lab_t, pred_t = preds_cache[i]
        img = img_t[0, 0].numpy()
        lab = lab_t[0, 0].numpy()
        prd = pred_t[0, 0].numpy()
        fig = plt.figure(figsize=(10, 3.2))
        ax1 = plt.subplot(1, 3, 1)
        ax1.imshow(img, cmap="gray"); ax1.set_title("Image"); ax1.axis("off")
        ax2 = plt.subplot(1, 3, 2)
        ax2.imshow(img, cmap="gray"); ax2.imshow(lab, alpha=0.35); ax2.set_title("Label"); ax2.axis("off")
        ax3 = plt.subplot(1, 3, 3)
        ax3.imshow(img, cmap="gray"); ax3.imshow(prd, alpha=0.35); ax3.set_title("Prédiction"); ax3.axis("off")
        p = os.path.join(out_dir, f"epoch_{epoch:02d}_sample_{i:02d}.png")
        plt.tight_layout()
        fig.savefig(p, dpi=120)
        plt.close(fig)
        saved_paths.append(p)
    return saved_paths

def print_memory_usage():
    """
    Affiche la RAM utilisée par le processus Python avec plus de détails
    """
    process = psutil.Process(os.getpid())
    mem = process.memory_info().rss / (1024 ** 2)
    mem_percent = process.memory_percent()
    
    # Mémoire système totale
    virtual_mem = psutil.virtual_memory()
    
    print(f"RAM utilisée : {mem:.1f} MB ({mem_percent:.1f}%) | "
          f"Système: {virtual_mem.percent}% utilisé")
    
    return mem, mem_percent


##############################
# Bloc 6 — Early Stopping (Arrêt anticipé)
##############################

class EarlyStopping:
    """
    Arrêt anticipé si la métrique (Dice) ne progresse plus.
    - patience : nombre d'époques sans amélioration avant arrêt
    - min_delta : seuil minimal d'amélioration pour considérer comme progrès
    """
    def __init__(self, patience=5, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = None
        self.counter = 0

    def step(self, score):
        if self.best_score is None or score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience

##############################
# Bloc 7 — Export ONNX (interopérabilité)
##############################

def export_onnx(model, sample_img, out_path="model.onnx"):
    """
    Exporte le modèle PyTorch au format ONNX (interopérabilité, inference rapide sur CPU/GPU, déploiement).
    - sample_img : batch torch.Tensor de forme [1, 1, H, W]
    - out_path : chemin du fichier ONNX
    """
    model.eval()
    torch.onnx.export(
        model, sample_img,
        out_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    print(f"Model exported to {out_path} (ONNX format)")

##############################
# Bloc 8 — Main et orchestration
##############################


##############################
# LOOCV (Leave-One-Out Cross-Validation)
##############################
def run_loocv(root_dir, arch_name, samples=None, epochs=5, lr=1e-3, seed=42):
    """
    Exécute une validation LOOCV sur les paires image/label trouvées dans root_dir.
    - root_dir : chemin vers le dataset (même répertoire utilisé par collect_image_label_pairs)
    - arch_name : nom de l'architecture (ex: "MobileUNet2D")
    - samples : si non None, limite le nombre d'échantillons (utile pour tests rapides)
    """
    print("[LOOCV] Collecte des paires depuis :", root_dir)
    all_pairs = collect_image_label_pairs(root_dir, max_samples=None)
    if samples is not None:
        all_pairs = all_pairs[:samples]
    n = len(all_pairs)
    if n < 2:
        raise RuntimeError(f"LOOCV requires at least 2 samples, found: {n}")
    print(f"[LOOCV] {n} samples will be used. Running LOOCV (this can be slow on CPU)...")
    results = []
    for i in range(n):
        print(f"--- Fold {i+1}/{n} ---")
        val_pair = [all_pairs[i]]
        train_pairs = [p for j, p in enumerate(all_pairs) if j != i]

        # define lightweight transforms similar to build_real_datasets
        train_transforms = Compose([
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstD(keys=["image", "label"]),
            Resized(keys=["image","label"], spatial_size=(256,256), mode=("bilinear","nearest")),
            ScaleIntensityd(keys=["image"]),
            ScaleIntensityd(keys=["label"], minv=0, maxv=1),
            EnsureTyped(keys=["image", "label"], device="cpu"),
        ])
        val_transforms = Compose([
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstD(keys=["image", "label"]),
            Resized(keys=["image","label"], spatial_size=(256,256), mode=("bilinear","nearest")),
            ScaleIntensityd(keys=["image"]),
            ScaleIntensityd(keys=["label"], minv=0, maxv=1),
            EnsureTyped(keys=["image", "label"], device="cpu"),
        ])

        train_ds = CacheDataset(data=train_pairs, transform=train_transforms, cache_rate=0.5, num_workers=0)
        val_ds = CacheDataset(data=val_pair, transform=val_transforms, cache_rate=0.5, num_workers=0)

        train_loader, val_loader = build_loaders(train_ds, val_ds, batch_size=1, num_workers=0)

        device = torch.device("cpu")
        model = build_model(arch_name, in_channels=1, out_channels=1).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = torch.nn.BCEWithLogitsLoss()

        dice_metric = DiceMetric(include_background=False, reduction="mean")
        post = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])

        best_val = 0.0
        for epoch in range(epochs):
            loss_tr = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
            val_dice, _ , _ = validate(model, val_loader, device)
            print(f"[LOOCV] Fold {i+1} Epoch {epoch+1}/{epochs} | train_loss {loss_tr:.4f} | val_dice {val_dice:.4f}")
            if val_dice > best_val:
                best_val = val_dice
        results.append(best_val)

    mean_dice = float(np.mean(results))
    std_dice = float(np.std(results))
    print("=== LOOCV SUMMARY ===")
    for k, r in enumerate(results):
        print(f"Fold {k+1}: best dice = {r:.4f}")
    print(f"Mean Dice = {mean_dice:.4f} ± {std_dice:.4f}")
    return results


def main():
    parser = argparse.ArgumentParser(description="MONAI US Segmentation UltraBones (CPU-friendly, Mémoire M2)")
    parser.add_argument("--root-dir", type=str, default="C:/data/AI_Ultrasound_dataset", help="Path to AI_ULTRASOUND_DATASET")
    parser.add_argument("--arch", type=str, default="MobileUNet2D", choices=["UNet", "AttentionUnet2D", "MobileUNet2D"], help="Architecture")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--samples", type=int, default=400)
    parser.add_argument("--val-samples", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--artifact-dir", type=str, default="artifacts")
    parser.add_argument("--viz-every", type=int, default=1)
    parser.add_argument("--viz-samples", type=int, default=3)
    parser.add_argument("--save-each-epoch", action="store_true")
    parser.add_argument("--wandb", action="store_true", default=False, help="Active le logging Weights & Biases")
    parser.add_argument("--wandb-project", type=str, default="ultrabones-us")
    parser.add_argument("--loocv", action="store_true", default=False, help="Active la validation Leave-One-Out (LOOCV)")
    parser.add_argument("--wandb-run-name", type=str, default="cpu-t490-run")
    parser.add_argument("--early-stopping", action="store_true", help="Active l'early stopping")
    parser.add_argument("--patience", type=int, default=5, help="Patience pour early stopping")
    parser.add_argument("--export-onnx", action="store_true", help="Export du modèle au format ONNX à la fin")
    parser.add_argument("--binarize-thr", type=float, default=0.5, help="Threshold used for binarization in validation")
    args = parser.parse_args()

    os.makedirs(args.artifact_dir, exist_ok=True)
    set_determinism(seed=args.seed)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = torch.device("cpu")

    print("MONAI / Torch config:"); print_config()

    # Préparation des datasets et loaders
    train_ds, val_ds, train_pairs, val_pairs = build_real_datasets(
        root_dir=args.root_dir,
        train_n=args.samples, val_n=args.val_samples, seed=args.seed
    )
    train_loader, val_loader = build_loaders(train_ds, val_ds, batch_size=args.batch_size)

    # Diagnostic: fraction moyenne de pixels positifs
    def mean_positive_fraction(pairs):
        fracs = []
        for p in pairs:
            arr = np.array(Image.open(p["label"])) / 255.0 if np.max(np.array(Image.open(p["label"]))) > 1 else np.array(Image.open(p["label"]))
            fracs.append(arr.mean())
        return float(np.mean(fracs)), fracs

    train_frac_mean, train_fracs = mean_positive_fraction(train_pairs)
    val_frac_mean, val_fracs = mean_positive_fraction(val_pairs)
    print(f"Mean positive pixel fraction - train: {train_frac_mean:.6f}, val: {val_frac_mean:.6f}")

    # save initial diagnostics
    with open(os.path.join(args.artifact_dir, "diagnostics_initial.json"), "w") as f:
        json.dump({
            "train_frac_mean": train_frac_mean,
            "val_frac_mean": val_frac_mean,
            "train_counts": len(train_pairs),
            "val_counts": len(val_pairs),
        }, f, indent=2)

    # Vérifier la distribution des valeurs dans les images et les masques
    debug_data_loader(train_loader, "train")
    debug_data_loader(val_loader, "val")

    total_start_time = time.time()
    epoch_times = []
    validation_times = []

    # Instancie le modèle
    model = build_model(args.arch, in_channels=1, out_channels=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2, 
        threshold=0.001, threshold_mode='abs'
    )

    # Loss selection (Recommandation: DiceCELoss pour sa stabilité et performance)
    print("Using DiceCELoss as the loss function.")
    loss_fn = DiceCELoss(sigmoid=True, to_onehot_y=False)

    # Logging Weights & Biases (W&B)
    wandb_run = None
    if args.wandb:
        try:
            wandb_run = wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name,
                config={
                    "arch": args.arch,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "samples": args.samples,
                    "val_samples": args.val_samples,
                    "seed": args.seed,
                    "lr": args.lr,
                    "binarize_thr": args.binarize_thr
                }
            )
        except Exception as e:
            print(f"[W&B] Logging désactivé (import/init échoué): {e}")

    best_dice = -1.0
    best_path = os.path.join(args.artifact_dir, "best_model.pth")
    metrics_history = []
    early_stopper = EarlyStopping(patience=args.patience) if args.early_stopping else None

    # Boucle principale d'entraînement/validation
    for epoch in range(1, args.epochs + 1):
        print_memory_usage()
        # Mesure du temps d'entraînement
        epoch_start_time = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        epoch_time = time.time() - epoch_start_time
        epoch_times.append(epoch_time)

        # Mesure du temps de validation
        val_start_time = time.time()
        val_metrics, preds_cache, stats_logits = extended_validate(model, val_loader, device, binarize_thr=args.binarize_thr)
        val_time = time.time() - val_start_time
        validation_times.append(val_time)

        val_dice = val_metrics['dice']

        # Affichage des métriques étendues
        scheduler.step(val_dice)
        # compute aggregated logits stats for reporting
        agg_logits_stats = {
            "mean_of_mean_sigmoid": float(np.mean([s["mean_sigmoid"] for s in stats_logits])) if stats_logits else 0.0,
            "max_of_max_sigmoid": float(np.max([s["max_sigmoid"] for s in stats_logits])) if stats_logits else 0.0,
        }
        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | "
              f"val_dice={val_dice:.4f} | val_iou={val_metrics['iou']:.4f} | "
              f"val_precision={val_metrics['precision']:.4f} | "
              f"val_recall={val_metrics['recall']:.4f} | "
              f"epoch_time={epoch_time:.1f}s | val_time={val_time:.1f}s | "
              f"logits_mean={agg_logits_stats['mean_of_mean_sigmoid']:.4f}")

        # Sauvegarde checkpoint si demandé
        if args.save_each_epoch:
            ep_path = os.path.join(args.artifact_dir, f"epoch_{epoch:02d}.pth")
            torch.save({
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "val_dice": val_dice,
                "arch": args.arch,
            }, ep_path)
            print(f"Saved epoch checkpoint to {ep_path}")

        # Sauvegarde best model
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save({
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "val_dice": val_dice,
                "arch": args.arch,
            }, best_path)
            print(f"Saved new best model to {best_path}")

        # Visualisation panels
        panel_paths = []
        if (epoch % args.viz_every) == 0:
            vis_dir = os.path.join(args.artifact_dir, "val_vis")
            panel_paths = save_val_panels(preds_cache, vis_dir, epoch, max_samples=args.viz_samples)

        # Logging W&B
        if wandb_run is not None:
            log_dict = {
                "train/loss": train_loss, 
                "val/dice": val_metrics['dice'],
                "val/iou": val_metrics['iou'],
                "val/precision": val_metrics['precision'],
                "val/recall": val_metrics['recall'],
                "time/epoch": epoch_time,
                "time/validation": val_time,
                "time/cumulative": sum(epoch_times) + sum(validation_times),
                "epoch": epoch,
                "logits_mean": agg_logits_stats['mean_of_mean_sigmoid']
            }
            images = []
            for p in panel_paths:
                try:
                    images.append(wandb.Image(p))
                except Exception: pass
            if images:
                log_dict["val/panels"] = images
            wandb.log(log_dict)

        metrics_history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_dice": float(val_dice),
            "epoch_time_seconds": float(epoch_time),
            "validation_time_seconds": float(val_time),
            "memory_usage_mb": float(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)),
            "logits_mean": agg_logits_stats['mean_of_mean_sigmoid']
        })

        # Early stopping : arrêt si pas de progrès
        if early_stopper and early_stopper.step(val_dice):
            print(f"Early stopping triggered at epoch {epoch}. Best Dice: {best_dice:.4f}")
            break
        
        # Nettoyage mémoire
        gc.collect()

    # Calcul du temps total
    total_time = time.time() - total_start_time

    # Sauvegarde config et historique final
    run_cfg = {
        "timestamp": datetime.now().isoformat(),
        "architecture": args.arch,
        "epochs": epoch,
        "batch_size": args.batch_size,
        "samples": args.samples,
        "val_samples": args.val_samples,
        "seed": args.seed,
        "lr": args.lr,
        "artifact_dir": args.artifact_dir,
        "torch_version": torch.__version__,
        "total_training_time_seconds": float(total_time),
        "average_epoch_time_seconds": float(np.mean(epoch_times)) if epoch_times else 0,
        "average_validation_time_seconds": float(np.mean(validation_times)) if validation_times else 0,
        "total_epochs_completed": len(epoch_times)
    }
    with open(os.path.join(args.artifact_dir, "run_config.json"), "w") as f:
        json.dump(run_cfg, f, indent=2)
    with open(os.path.join(args.artifact_dir, "metrics_history.json"), "w") as f:
        json.dump(metrics_history, f, indent=2)

    print(f"Wrote config to {os.path.join(args.artifact_dir, 'run_config.json')}")
    print(f"Wrote metrics history to {os.path.join(args.artifact_dir, 'metrics_history.json')}")

    # Export ONNX si demandé
    if args.export_onnx:
        inference_metrics = benchmark_inference_time(model, val_loader, device)
        run_cfg.update(inference_metrics)
        print(f"Inférence: {inference_metrics['mean_inference_time_per_image_seconds']*1000:.1f}ms/image "
              f"({inference_metrics['fps']:.1f} FPS)")

    # Sauvegarde finale
    with open(os.path.join(args.artifact_dir, "run_config.json"), "w") as f:
        json.dump(run_cfg, f, indent=2)

    with open(os.path.join(args.artifact_dir, "metrics_history.json"), "w") as f:
        json.dump(metrics_history, f, indent=2)

    # Export des métriques de temps détaillées
    time_metrics = {
        "epoch_times_seconds": epoch_times,
        "validation_times_seconds": validation_times,
        "total_training_time_seconds": float(total_time)
    }
    with open(os.path.join(args.artifact_dir, "time_metrics.json"), "w") as f:
        json.dump(time_metrics, f, indent=2)

    # Save diagnostics including logits stats histogram
    try:
        diagnostics = {
            "train_frac_mean": train_frac_mean,
            "val_frac_mean": val_frac_mean,
            "metrics_history": metrics_history,
            "logits_stats_sample": stats_logits if 'stats_logits' in locals() else []
        }
        with open(os.path.join(args.artifact_dir, "diagnostics.json"), "w") as f:
            json.dump(diagnostics, f, indent=2)
    except Exception as e:
        print(f"Failed to write diagnostics: {e}")

    print(f"\n=== SYNTHÈSE TEMPS D'EXÉCUTION ===")
    print(f"Temps total: {total_time:.1f}s ({total_time/60:.1f}min)")
    if epoch_times:
        print(f"Temps moyen par epoch: {np.mean(epoch_times):.1f}s")
    if validation_times:
        print(f"Temps moyen de validation: {np.mean(validation_times):.1f}s")
    if metrics_history:
        print(f"RAM max utilisée: {max([m['memory_usage_mb'] for m in metrics_history]):.1f}MB")

    # Export ONNX si demandé (export réel - nécessite package onnx installé)
    if args.export_onnx:
        try:
            sample_img = val_ds[0]["image"].unsqueeze(0)
            export_onnx(model, sample_img, out_path=os.path.join(args.artifact_dir, "best_model.onnx"))
        except Exception as e:
            print(f"ONNX export failed: {e}")

    print("Done.")

if __name__ == "__main__":
    main()