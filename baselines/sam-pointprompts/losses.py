import torch
import torch.nn as nn
from skimage.metrics import structural_similarity as ssim_metric

class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, gamma=1.33, smooth=1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, pred, target):
        pred = pred.view(-1)
        target = target.view(-1)
        tp = (pred * target).sum()
        fp = ((1 - target) * pred).sum()
        fn = (target * (1 - pred)).sum()
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return torch.pow((1 - tversky), self.gamma)

class SSIMLoss(nn.Module):
    """
    Non-differentiable SSIM wrapper (uses skimage); contributes no gradient.
    Kept to match your original training recipe.
    """
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):
        p = pred.detach().cpu().squeeze().numpy()
        t = target.detach().cpu().squeeze().numpy()
        ssim_val = ssim_metric(p, t, data_range=1.0)
        return 1.0 - torch.tensor(ssim_val, dtype=pred.dtype, device=pred.device)
