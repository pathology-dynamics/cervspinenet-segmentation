import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim_metric
from medpy.metric.binary import hd95


def dice(pred, target, eps: float = 1e-6):
    return (2 * (pred * target).sum() + eps) / (pred.sum() + target.sum() + eps)


def iou(pred, target, eps: float = 1e-6):
    inter = (pred * target).sum()
    union = pred.sum() + target.sum() - inter
    return inter / (union + eps)


def precision(pred, target, eps: float = 1e-6):
    tp = (pred * target).sum()
    fp = (pred * (1 - target)).sum()
    return tp / (tp + fp + eps)


def recall(pred, target, eps: float = 1e-6):
    tp = (pred * target).sum()
    fn = ((1 - pred) * target).sum()
    return tp / (tp + fn + eps)


def f1_score(pred, target, eps: float = 1e-6):
    p, r = precision(pred, target, eps), recall(pred, target, eps)
    return (2 * p * r + eps) / (p + r + eps)


def ssim_score(pred, target):
    # expects tensors in [0,1]; operate on CPU numpy
    pred_np = pred.squeeze().detach().cpu().numpy()
    tgt_np = target.squeeze().detach().cpu().numpy()
    # use small window as in your original script
    return ssim_metric(pred_np, tgt_np, data_range=1.0, win_size=3)


def hd95_score(pred, target):
    p = pred.detach().cpu().numpy().astype(bool)
    t = target.detach().cpu().numpy().astype(bool)
    return hd95(p, t) if np.any(p) and np.any(t) else np.nan


def vs(pred, target, eps: float = 1e-6):
    return 1 - abs(pred.sum() - target.sum()) / (pred.sum() + target.sum() + eps)
