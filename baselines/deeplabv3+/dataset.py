# baseline/deeplabv3+/dataset.py
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

class SegmentationDataset(Dataset):
    def __init__(self, image_dir, mask_dir, resize=(512, 512), mask_suffix="_mask", ext=".png"):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_ids = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(ext)])
        self.resize = resize
        self.mask_suffix = mask_suffix
        self.ext = ext

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_name = self.image_ids[idx]
        stem = os.path.splitext(img_name)[0]
        image_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, f"{stem}{self.mask_suffix}{self.ext}")

        # RGB image in [0,1]
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # mask as {0,1}
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {mask_path}")
        mask = (mask > 0).astype(np.float32)

        if self.resize:
            image = cv2.resize(image, self.resize, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, self.resize, interpolation=cv2.INTER_NEAREST)

        image = torch.from_numpy(image).permute(2, 0, 1).float()   # 3xHxW
        mask = torch.from_numpy(mask).unsqueeze(0).float()         # 1xHxW
        return image, mask
