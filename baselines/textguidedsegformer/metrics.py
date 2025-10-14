import numpy as np
import torch
from medpy.metric.binary import hd95
from skimage.metrics import structural_similarity as ssim_metric

def dice(p, t, eps=1e-6):
    """
    Calculate Dice coefficient between prediction and target.
    
    Args:
        p: Prediction tensor
        t: Target tensor
        eps: Epsilon for numerical stability
    
    Returns:
        Dice coefficient
    """
    return (2 * (p * t).sum() + eps) / (p.sum() + t.sum() + eps)

def iou(p, t, eps=1e-6):
    """
    Calculate Intersection over Union (IoU) between prediction and target.
    
    Args:
        p: Prediction tensor
        t: Target tensor
        eps: Epsilon for numerical stability
    
    Returns:
        IoU score
    """
    return (p * t).sum() / (p.sum() + t.sum() - (p * t).sum() + eps)

def precision(p, t, eps=1e-6):
    """
    Calculate precision between prediction and target.
    
    Args:
        p: Prediction tensor
        t: Target tensor
        eps: Epsilon for numerical stability
    
    Returns:
        Precision score
    """
    return (p * t).sum() / (p.sum() + eps)

def recall(p, t, eps=1e-6):
    """
    Calculate recall between prediction and target.
    
    Args:
        p: Prediction tensor
        t: Target tensor
        eps: Epsilon for numerical stability
    
    Returns:
        Recall score
    """
    return (p * t).sum() / (t.sum() + eps)

def f1_score(p, t, eps=1e-6):
    """
    Calculate F1 score between prediction and target.
    
    Args:
        p: Prediction tensor
        t: Target tensor
        eps: Epsilon for numerical stability
    
    Returns:
        F1 score
    """
    prec, rec = precision(p, t), recall(p, t)
    return (2 * prec * rec + eps) / (prec + rec + eps)

def vs(p, t, eps=1e-6):
    """
    Calculate Volume Similarity between prediction and target.
    
    Args:
        p: Prediction tensor
        t: Target tensor
        eps: Epsilon for numerical stability
    
    Returns:
        Volume similarity score
    """
    return 1 - abs(p.sum() - t.sum()) / (p.sum() + t.sum() + eps)

def hd95_score(p, t):
    """
    Calculate 95th percentile Hausdorff Distance between prediction and target.
    
    Args:
        p: Prediction tensor
        t: Target tensor
    
    Returns:
        HD95 score or NaN if either prediction or target is empty
    """
    p_np, t_np = p.cpu().numpy().astype(bool), t.cpu().numpy().astype(bool)
    return hd95(p_np, t_np) if np.any(p_np) and np.any(t_np) else np.nan

def ssim_score(pred, target):
    """
    Calculate Structural Similarity Index (SSIM) between prediction and target.
    
    Args:
        pred: Prediction tensor
        target: Target tensor
    
    Returns:
        SSIM score
    """
    return ssim_metric(pred.squeeze().cpu().numpy(), target.squeeze().cpu().numpy(), data_range=1.0)

def calculate_all_metrics(pred, target):
    """
    Calculate all metrics for given prediction and target.
    
    Args:
        pred: Prediction tensor (binary)
        target: Target tensor (binary)
    
    Returns:
        Dictionary containing all metric scores
    """
    metrics = {
        'Dice': dice(pred, target).item(),
        'IoU': iou(pred, target).item(),
        'Precision': precision(pred, target).item(),
        'Recall': recall(pred, target).item(),
        'F1_Score': f1_score(pred, target).item(),
        'VS': vs(pred, target).item(),
        'SSIM': ssim_score(pred, target),
        'HD95': hd95_score(pred.squeeze(), target.squeeze())
    }
    return metrics

def calculate_batch_metrics(pred_batch, target_batch):
    """
    Calculate metrics for a batch of predictions and targets.
    
    Args:
        pred_batch: Batch of prediction tensors
        target_batch: Batch of target tensors
    
    Returns:
        List of dictionaries with metrics for each item in batch
    """
    batch_metrics = []
    for pred, target in zip(pred_batch, target_batch):
        if pred.dim() == 4:  # If batch dimension exists
            pred = pred.squeeze(0)
        if target.dim() == 4:  # If batch dimension exists
            target = target.squeeze(0)
        batch_metrics.append(calculate_all_metrics(pred, target))
    return batch_metrics