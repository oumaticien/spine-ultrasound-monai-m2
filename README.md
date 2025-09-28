# 2D Spine Ultrasound Segmentation via Deep Learning (M2 Research - ESP Dakar)

This repository contains the source code for the experimental pipeline developed as part of a Master 2 Research thesis in Engineering Sciences (Computer Science and Complex Systems Simulation option) at the École Supérieure Polytechnique (ESP) of Dakar.

## Research Topic
Design, implementation, and evaluation of a 2D spine segmentation pipeline from clinical ultrasound images, adapted for a resource-constrained (CPU-only) environment. This work leverages the **MONAI** (Medical Open Network for Artificial Intelligence) and **PyTorch** frameworks.

## 1. Reproducibility Environment

The pipeline was tested and optimized for operation in a CPU-only environment, simulating the constraints often found in research settings with limited access to high-end GPUs.

| Category | Details |
| :--- | :--- |
| **Software (Key Versions)** | MONAI **1.5.0**, Pytorch **2.5.1**, Numpy **2.0.1** |
| **Operating System** | Windows (based on execution log) |
| **Hardware CPU** | Intel Core i5-8265U |
| **Hardware GPU** | Intel UHD Graphics 620 (Not utilized for training) |
| **RAM** | 16 GB |

## 2. Data

The experiment was validated using a public dataset to ensure the pipeline's functional integrity, in line with the thesis's guidelines.

### **Training Dataset (Validation)**
The pipeline uses the public dataset **AI\_Ultrasound\_dataset** from the **UltraBones100k** project.

* **Source:** [UltraBones100k Repository](https://github.com/luohwu/UltraBones100k)
* **License:** Please consult the specific license of the UltraBones100k repository before any commercial use or data redistribution.
* **Instructions:** Refer to the `data/README.md` file for download instructions and directory structure.

### **Clinical Dataset (Excluded from Repository)**
Data from the Fann University Hospital Center (CHU de Fann) in Dakar, annotated via 3D Slicer, are **not** included in this repository due to confidentiality concerns and ongoing annotation/conversion process (format `.mrb`).

## 3. Installation and Usage

### **Installing Dependencies**
Create and activate a Python environment (Anaconda/Miniconda is recommended), then install the required packages:

```bash
# Create the environment
conda create -n ultrasound-seg python=3.10
conda activate ultrasound-seg

# Install dependencies
pip install -r requirements.txt