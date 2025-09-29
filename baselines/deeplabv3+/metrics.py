# baseline/deeplabv3+/metrics.py
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim
from medpy.metric.binary import hd95 as _hd95

def dice_score(pred, target, eps=1e-5):
    pred = pred.flatten()
    target = target.flatten()
    return (2. * (pred * target).sum() + eps) / (pred.sum() + target.sum() + eps)

def iou_score(pred, target, eps=1e-5):
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + eps) / (union + eps)

def ssim_score(pred, target):
    # expects 2D arrays in [0,1]
    p = pred.detach().cpu().squeeze().numpy().astype(np.float32)
    t = target.detach().cpu().squeeze().numpy().astype(np.float32)
    return float(ssim(p, t, data_range=1.0))

def hd95_safe(pred, target):
    p = pred.detach().cpu().squeeze().numpy().astype(bool)
    t = target.detach().cpu().squeeze().numpy().astype(bool)
    if np.any(p) and np.any(t):
        return float(_hd95(p, t))
    return float("nan")

def volumetric_similarity(pred, gt, eps=1e-5):
    return 1.0 - abs(pred.sum() - gt.sum()) / (pred.sum() + gt.sum() + eps)
