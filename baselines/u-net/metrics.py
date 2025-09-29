import numpy as np, torch
from skimage.metrics import structural_similarity as ssim
from medpy.metric.binary import hd95

def dice_score(pred, target, eps: float = 1e-8):
    return (2 * (pred * target).sum() + eps) / (pred.sum() + target.sum() + eps)

def iou_score(pred, target, eps: float = 1e-8):
    inter = (pred * target).sum()
    union = pred.sum() + target.sum() - inter
    return (inter + eps) / (union + eps)

def volumetric_similarity(pred, target, eps: float = 1e-8):
    return 1 - torch.abs(pred.sum() - target.sum()) / (pred.sum() + target.sum() + eps)

def ssim_score(pred, target):
    """pred/target: tensors [B,1,H,W] (0/1). Returns scalar float."""
    p = pred.detach().cpu().squeeze().numpy().astype(np.float32)
    t = target.detach().cpu().squeeze().numpy().astype(np.float32)
    return float(ssim(t, p, data_range=1.0))

def hd95_safe(pred, target):
    """Returns float or NaN if either mask is empty."""
    p = pred.detach().cpu().squeeze().numpy().astype(bool)
    t = target.detach().cpu().squeeze().numpy().astype(bool)
    if np.any(p) and np.any(t):
        return float(hd95(p, t))
    return float("nan")
