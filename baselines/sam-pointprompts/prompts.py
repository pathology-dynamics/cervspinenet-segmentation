import torch
import numpy as np
from scipy.ndimage import center_of_mass

def get_point_prompt_from_mask(mask_tensor: torch.Tensor):
    """
    Compute a single positive point at the mask centroid for each item.
    Args:
      mask_tensor: FloatTensor [B,1,H,W] in {0,1}
    Returns:
      point_coords: FloatTensor [B,1,2] with (x,y)
      point_labels: LongTensor  [B,1]   with 1 (positive)
    """
    assert mask_tensor.ndim == 4 and mask_tensor.shape[1] == 1
    b, _, h, w = mask_tensor.shape
    coords = []
    for i in range(b):
        m = mask_tensor[i, 0].detach().cpu().numpy().astype(np.uint8)
        if m.sum() == 0:
            coords.append([w // 2, h // 2])
        else:
            cy, cx = center_of_mass(m)
            coords.append([float(cx), float(cy)])
    point_coords = torch.tensor(coords, dtype=torch.float32, device=mask_tensor.device).unsqueeze(1)
    point_labels = torch.ones((b, 1), dtype=torch.long, device=mask_tensor.device)
    return point_coords, point_labels

def get_center_point_prompt(image_hw, device):
    """
    Center point for inference (no mask available).
    image_hw: (H, W)
    """
    h, w = image_hw
    point = torch.tensor([[w // 2, h // 2]], dtype=torch.float32, device=device)  # [1,2]
    label = torch.tensor([[1]], dtype=torch.long, device=device)                  # [1,1]
    return point, label
