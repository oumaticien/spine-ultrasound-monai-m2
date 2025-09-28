#!/bin/bash
# Main experiment execution script (MobileUNet2D on UltraBones)
# Ensure your Conda or Venv environment (ultrasound-seg) is activated beforehand.

python monai_us_ultrabones_pipeline.py \
    --arch MobileUNet2D \
    --samples 800 \
    --val-samples 160 \
    --epochs 60 \
    --batch-size 8 \
    --lr 8e-4 \
    --loocv \
    --artifact-dir "artifacts_REPRODUCIBILITY_2025" \
    --early-stopping \
    --save-each-epoch \
    --patience 7 \
    --viz-every 5 \
    --viz-samples 5 \
    --wandb \
    --wandb-project spine-ultrasound \
    --wandb-run-name mue-moyen-v3.8.4-REPRODUCIBILITY