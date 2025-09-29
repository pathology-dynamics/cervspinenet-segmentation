import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim_metric
from medpy.metric.binary import hd95

def dice_coefficient(pred, target, eps=1e-6):
    pred, target = pred.view(-1), target.view(-1)
    inter = (pred * target).sum()
    return (2. * inter + eps) / (pred.sum() + target.sum() + eps)

def iou_score(pred, target, eps=1e-6):
    pred, target = pred.view(-1), target.view(-1)
    inter = (pred * target).sum()
    union = pred.sum() + target.sum() - inter
    return (inter + eps) / (union + eps)

def precision(pred, target, eps=1e-6):
    pred, target = pred.view(-1), target.view(-1)
    tp = (pred * target).sum()
    fp = (pred * (1 - target)).sum()
    return (tp + eps) / (tp + fp + eps)

def recall(pred, target, eps=1e-6):
    pred, target = pred.view(-1), target.view(-1)
    tp = (pred * target).sum()
    fn = ((1 - pred) * target).sum()
    return (tp + eps) / (tp + fn + eps)

def f1_score(pred, target, eps=1e-6):
    p = precision(pred, target, eps)
    r = recall(pred, target, eps)
    return (2 * p * r + eps) / (p + r + eps)

def ssim_score(pred, target):
    p = pred.squeeze().detach().cpu().numpy().astype(np.float32)
    t = target.squeeze().detach().cpu().numpy().astype(np.float32)
    return float(ssim_metric(p, t, data_range=1.0))

def hd95_safe(pred, target):
    p = pred.squeeze().detach().cpu().numpy().astype(bool)
    t = target.squeeze().detach().cpu().numpy().astype(bool)
    if np.any(p) and np.any(t):
        try:
            return float(hd95(p, t))
        except Exception:
            return float("nan")
    return float("nan")

def volumetric_similarity(pred, target, eps=1e-6):
    ps = pred.sum().item()
    ts = target.sum().item()
    return 1.0 - abs(ps - ts) / (ps + ts + eps)