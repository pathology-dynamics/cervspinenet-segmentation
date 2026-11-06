# CervSpineNet #

<img width="900" height="900" alt="image" src="https://github.com/user-attachments/assets/44949d07-9a85-4d95-8e3e-247bb7f01ffb" />

## A Hybrid Segmentation Approach for Extracting Cervical Spinous Processes from Radiographs ##       

This repository provides the model implementation, training code, and baseline methods accompanying the [CervSpineNet publication](https://doi.org/10.3389/fbioe.2025.1733689)  

This model uses a lightweight U-Net-style decoder enhanced with residual and SE blocks in conjunction with a SAM ViT-B encoder to perform binary segmentation of cervical spinous process structures.  To balance overlap, boundaries, and structure, it is trained end-to-end using AdamW (differential LRs) and a composite loss—Dice, Focal Tversky, Hausdorff (DT), and SSIM.  A thorough understanding of segmentation quality is provided by the evaluation, which includes Dice, IoU, Precision/Recall/F1, SSIM, HD95, and Volumetric Similarity.

### Dataset ###
The manually annotated dataset used in this study is publicly available on Zenodo:

[CervSpineNet-CSXA-500: Manual Pixel-Level Annotations of Cervical Spinous Processes for X-ray Segmentation](https://doi.org/10.5281/zenodo.23538718)

The dataset comprises 500 lateral cervical radiographs from CSXA, paired with manually generated binary segmentation masks. It additionally includes C1–C7 level-labeled masks, COCO-format annotations, image-level metadata, and the original 400/100 training/testing split.

Detailed documentation is available in the dataset's README on Zenodo.

### Model Architecture ###   
The Transformer-CNN hybrid's architecture and the pathway for a cervical spine radiograph through the model developed in this approach is given below:

<img width="1649" height="1093" alt="image" src="https://github.com/user-attachments/assets/0bce7d51-b96e-4e6a-b66f-8f4f7db3542b" />



### Model Weights ### 
Normal Data Trained - [cervspinenet_normaldata_trained_checkpoint](https://gtvault-my.sharepoint.com/:u:/g/personal/jsawant7_gatech_edu/EZ-MitmjukJJtV8tOlfWBa4BJ-d2aGGLThT1uCvTwCJtWA?e=uvx1ph)  
CLAHE Data Trained - [cervspinenet_clahedata_trained_checkpoint](https://gtvault-my.sharepoint.com/:u:/g/personal/jsawant7_gatech_edu/EYKGsSi4cfZNnNqMQOxMNZUB5h0hStlsrS5H0lBZw-GnAA?e=IC263H)   
Augmented Data Trained - [cervspinenet_augmenteddata_trained_checkpoint](https://gtvault-my.sharepoint.com/:u:/g/personal/jsawant7_gatech_edu/EWoEKTYwbAJMrc-PGWSDe30BgGfEMVTY6F1n25lXhN4XIQ?e=FjQyib)    

### Installation

All of the experiments are implemented on pytorch 2.6.0. Install all libraries and dependencies from [requirements.txt](https://github.com/pathology-dynamics/cervspinenet-segmentation/blob/main/requirements.txt)

### Usage ###

#### 1. Download model paths: ####
   Download the pre-trained model weights for the cervspinenet model from *Model Weights*. This hybrid model uses a Vision Transformer-based encoder (ViT-b) which is extracted from SAM's segment_anything package in Python. Download the SAM weights from here: [SAM_ViTb](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth).
   
 #### 2. Data Preparation: ####

To reproduce the original CervSpineNet experiments, download `images.zip`, `masks_binary.zip`, and `splits.csv` from [Zenodo](https://doi.org/10.5281/zenodo.23538718).

Alternatively, run the provided dataset preparation script:

```
python scripts/prepare_data.py
```
The script automatically downloads the required files and organizes them into the original 400/100 train/test split under the `data/` directory.

**Requirements:** Python 3.10 or later. No additional packages or environment setup are required for dataset preparation.

If the dataset files have already been downloaded, they can be prepared without redownloading:

```
python scripts/prepare_data.py --local-files path/to/downloads
```

The original CervSpineNet experiments use binary segmentation masks for training and evaluation.

#### 3. Environment ####

Please set up a Python 3.10 environment before using the "pip install -r requirements.txt" command to install the dependencies.

#### 4. Train/Test or Inference ####

Depending on your use, you can either train the cervspine net on the given curated dataset using [train.py](https://github.com/pathology-dynamics/cervspinenet-segmentation/blob/main/cervspinenet/train.py) or make the trained model predict masks on cervical radiographs of your choice using [infer.py](https://github.com/pathology-dynamics/cervspinenet-segmentation/blob/main/cervspinenet/infer.py).

#### 5. Baseline Comparison

The [baselines](https://github.com/pathology-dynamics/cervspinenet-segmentation/tree/main/baselines) folder contains the fine-tuning codes for different models implemented in this research for comparison with the cervspinenet model. You can either use these for training/testing and inference on the curated dataset or some other dataset that includes radiographs and their masks.

### Data Use and Licensing ###    
The CervSpineNet-CSXA-500 dataset is publicly available on Zenodo under the Creative Commons Attribution 4.0 International (CC BY 4.0) license.

Users must provide appropriate attribution when redistributing or adapting the dataset, in accordance with the CC BY 4.0 license.

For academic use, researchers are requested to cite the original CervSpineNet publication when using the model or methodology, and the Zenodo dataset record when using the released segmentation annotations.

For further information regarding licensing, attribution, and data provenance, refer to the dataset README on Zenodo.

### Citation ###    

If you use the CervSpineNet model or methodology in your research, please cite:
#### CervSpineNet Publication: ####
Sawant JS, Moukheiber L, Nair A, Mahajan A, Byun J, Pichaimani I, Yoon ST, Martin CT and Mitchell CS (2026) CervSpineNet: a hybrid deep learning-based approach for the segmentation of cervical spinous processes. Front. Bioeng. Biotechnol. 13:1733689. doi: 10.3389/fbioe.2025.1733689

If you use the publicly released annotations, please also cite:
#### CervSpineNet-CSXA-500 Dataset: ####
Nair, A. A., Sawant, J. S., & Mitchell, C. S. (2026). CervSpineNet-CSXA-500: Manual Pixel-Level Annotations of Cervical Spinous Processes for X-ray Segmentation (Version 1.0) \[Data set\]. Zenodo. https://doi.org/10.5281/zenodo.23538718
