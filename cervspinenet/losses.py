import torch
import torch.nn as nn
import numpy as np
from scipy.ndimage import distance_transform_edt


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = pred.view(-1)
        target = target.view(-1)
        intersection = (pred * target).sum()
        return 1 - (2.0 * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)


class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, gamma=0.75, smooth=1e-6):
        super().__init__()
        self.alpha, self.beta, self.gamma, self.smooth = alpha, beta, gamma, smooth

    def forward(self, pred, target):
        pred = pred.view(-1)
        target = target.view(-1)
        tp = (pred * target).sum()
        fn = ((1 - pred) * target).sum()
        fp = (pred * (1 - target)).sum()
        tversky = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
        return (1 - tversky) ** self.gamma


def compute_distance_map(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(bool)
    neg_mask = ~mask
    dist_out = distance_transform_edt(neg_mask)
    dist_in = distance_transform_edt(mask)
    return dist_out + dist_in


class HausdorffDTLoss(nn.Module):
    """
    Non-differentiable surrogate using distance transforms on binarized preds/targets (as in your script).
    """
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):
        pred_np = (pred.squeeze().detach().cpu().numpy() > 0.5).astype(np.uint8)
        target_np = (target.squeeze().detach().cpu().numpy() > 0.5).astype(np.uint8)
        pred_dm = compute_distance_map(pred_np)
        target_dm = compute_distance_map(target_np)
        pred_dm = torch.tensor(pred_dm, dtype=torch.float32, device=target.device)
        target_dm = torch.tensor(target_dm, dtype=torch.float32, device=target.device)
        return torch.mean(torch.abs(pred_dm - target_dm))
