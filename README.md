# CervSpineNet #

<img width="900" height="900" alt="image" src="https://github.com/user-attachments/assets/44949d07-9a85-4d95-8e3e-247bb7f01ffb" />

## A Hybrid Segmentation Approach for Extracting Cervical Spinous Processes from Radiographs ##       

This repository holds the code and data for: https://doi.org/10.3389/fbioe.2025.1733689  

This model uses a lightweight U-Net-style decoder enhanced with residual and SE blocks in conjunction with a SAM ViT-B encoder to perform binary segmentation of cervical spinous process structures.  To balance overlap, boundaries, and structure, it is trained end-to-end using AdamW (differential LRs) and a composite loss—Dice, Focal Tversky, Hausdorff (DT), and SSIM.  A thorough understanding of segmentation quality is provided by the evaluation, which includes Dice, IoU, Precision/Recall/F1, SSIM, HD95, and Volumetric Similarity.

### Model Architecture ###   
The Transformer-CNN hybrid's architecture and the pathway for a cervical spine radiograph through the model developed in this approach is given below:

<img width="1649" height="1093" alt="image" src="https://github.com/user-attachments/assets/0bce7d51-b96e-4e6a-b66f-8f4f7db3542b" />



### Model Weights ### 
Normal Data Trained - [cervspinenet_normaldata_trained_checkpoint](https://gtvault-my.sharepoint.com/:u:/g/personal/jsawant7_gatech_edu/EZ-MitmjukJJtV8tOlfWBa4BJ-d2aGGLThT1uCvTwCJtWA?e=uvx1ph)  
CLAHE Data Trained - [cervspinenet_clahedata_trained_checkpoint](https://gtvault-my.sharepoint.com/:u:/g/personal/jsawant7_gatech_edu/EYKGsSi4cfZNnNqMQOxMNZUB5h0hStlsrS5H0lBZw-GnAA?e=IC263H)   
Augmented Data Trained - [cervspinenet_augmenteddata_trained_checkpoint](https://gtvault-my.sharepoint.com/:u:/g/personal/jsawant7_gatech_edu/EWoEKTYwbAJMrc-PGWSDe30BgGfEMVTY6F1n25lXhN4XIQ?e=FjQyib)    

### Installation

All of the experiments are implemented on pytorch 2.6.0. Install all libraries and dependencies from [requirements.txt](https://github.com/pathology-dynamics/cervspinenet/blob/main/requirements.txt)

### Usage ###

#### 1. Download model paths: ####
   Download the pre-trained model weights for the cervspinenet model from *Model Weights*. This hybrid model uses a Vision Transformer-based encoder (ViT-b) which is extracted from SAM's segment_anything package in Python. Download the SAM weights from here: [SAM_ViTb](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth).
   
 #### 2. Data Preparation: ####
   The dataset curated for this study is placed in [data](https://github.com/pathology-dynamics/cervspinenet/tree/main/data). Use the [train](https://github.com/pathology-dynamics/cervspinenet/tree/main/data/train) and [test](https://github.com/pathology-dynamics/cervspinenet/tree/main/data/test) folders that include *images* and their respective *labels* or masks. A random split of 80-20 has been performed on the original dataset and included in the repository.

#### 3. Environment ####

Please set up a Python 3.10 environment before using the "pip install -r requirements.txt" command to install the dependencies.

#### 4. Train/Test or Inference ####

Depending on your use, you can either train the cervspine net on the given curated dataset using [train.py](https://github.com/pathology-dynamics/cervspinenet/blob/main/cervspinenet/train.py) or make the trained model predict masks on cervical radiographs of your choice using [infer.py](https://github.com/pathology-dynamics/cervspinenet/blob/main/cervspinenet/infer.py).

#### 5. Baseline Comparison

The [baselines](https://github.com/pathology-dynamics/cervspinenet/tree/main/baselines) folder contains the fine-tuuning codes for different models implemented in this research for comparison with the cervspinenet model. You can either use these for training/testing and inference on the curated dataset or some other dataset that includes radiographs and their masks.

### Data Use Statement ###    
The curated dataset open-sourced using this repository is free to use but the paper published on this repo has to be cited as mentioned in the **Citation** section below.  

### Citation ###    

Sawant JS, Moukheiber L, Nair A, Mahajan A, Byun J, Pichaimani I, Yoon ST, Martin CT and Mitchell CS (2026) CervSpineNet: a hybrid deep learning-based approach for the segmentation of cervical spinous processes. Front. Bioeng. Biotechnol. 13:1733689. doi: 10.3389/fbioe.2025.1733689
