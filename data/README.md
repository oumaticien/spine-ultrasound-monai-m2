# Instructions for the UltraBones Dataset

This directory is a placeholder for the UltraBones100k dataset used to validate the pipeline.

## 1. Downloading Public Data
The pipeline is compatible with the directory structure of the **UltraBones100k** repository:

1.  Clone or download the dataset from its official repository:
    [https://github.com/luohwu/UltraBones100k](https://github.com/luohwu/UltraBones100k)

2.  Place the content (the `AI_Ultrasound_dataset` folder) into a directory of your choice.

3.  When executing the script `monai_us_ultrabones_pipeline.py`, you will need to specify the root path to this folder via an argument (not shown in `run_experiment.sh` but required by the script itself).

## 2. CHU de Fann Data (Excluded)
The clinical data (ultrasound images, `.mrb`) from CHU de Fann are sensitive and **must not be added** to this repository. They require specific authorization and a conversion process not documented here.