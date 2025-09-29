import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T

class CervicalSpineDataset(Dataset):
    """
    Returns (image, mask, filename).
      - image: FloatTensor [3,H,W] in [0,1]
      - mask : FloatTensor [1,H,W] in {0,1}
    """
    def __init__(self, image_dir, mask_dir, resize=(1024, 1024)):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_filenames = sorted(os.listdir(image_dir))
        self.mask_filenames = sorted(os.listdir(mask_dir))
        assert len(self.image_filenames) == len(self.mask_filenames), \
            "Images and masks count mismatch."

        self.transform_img = T.Compose([
            T.ToPILImage(),
            T.Resize(resize),
            T.ToTensor(),               # -> [0,1]
        ])
        self.transform_mask = T.Compose([
            T.ToPILImage(),
            T.Resize(resize, interpolation=T.InterpolationMode.NEAREST),
            T.ToTensor(),               # -> [0,1]
        ])

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        img_name = self.image_filenames[idx]
        mask_name = self.mask_filenames[idx]

        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)

        # RGB image -> [0,1]
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Mask -> binary {0,1}
        m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise FileNotFoundError(f"Could not read mask: {mask_path}")
        m = (m > 127).astype(np.float32)

        img = self.transform_img((rgb * 255).astype(np.uint8))      # [3,H,W]
        mask = self.transform_mask((m * 255).astype(np.uint8))      # [1,H,W]
        mask = (mask > 0.5).float()

        return img, mask, img_name
