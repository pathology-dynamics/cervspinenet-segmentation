#!/usr/bin/env python3
# baselines/u-net/dataset.py
import os, glob, cv2, torch
from torch.utils.data import Dataset
import torchvision.transforms as T

class CervicalDataset(Dataset):
    """
    Grayscale images (*.png) with masks named *_mask.png.
    Resizes to (256, 256) and returns tensors in [0,1].
    """
    def __init__(self, img_dir, mask_dir, size=(256, 256)):
        self.img_paths  = sorted(glob.glob(os.path.join(img_dir, "*.png")))
        self.mask_paths = [
            os.path.join(mask_dir, os.path.basename(p).replace(".png", "_mask.png"))
            for p in self.img_paths
        ]
        self.to_tensor = T.Compose([T.ToTensor(), T.Resize(size)])

    def __len__(self): return len(self.img_paths)

    def __getitem__(self, idx):
        img  = cv2.imread(self.img_paths[idx],  cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        if img is None:  raise FileNotFoundError(self.img_paths[idx])
        if mask is None: raise FileNotFoundError(self.mask_paths[idx])

        img_t  = self.to_tensor(img)             # [1,H,W], float in [0,1]
        mask_t = self.to_tensor(mask)            # [1,H,W], float in [0,1]
        mask_t = (mask_t > 0.5).float()
        return img_t.float(), mask_t