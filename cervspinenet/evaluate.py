#This Script contains the code for calculating the best and mean metrics of the hybrid model across all images in the testing dataset

# hybrid_model/evaluate.py
import os
import argparse
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader

from .models import SAMViT_UNet
from .data import CervicalSpineDataset
from .metrics import (
    dice, iou, precision, recall, f1_score,
    ssim_score, hd95_score, vs
)

# Extra simple metrics used in your original script
def mae(pred, target):
    # mean absolute error over probabilities (not binarized)
    return torch.abs(pred - target).mean().item()

def accuracy(pred_bin, target):
    return (pred_bin == target).float().mean().item()

def tpr(pred_bin, target, eps=1e-6):
    tp = (pred_bin * target).sum()
    p  = target.sum()
    return (tp / (p + eps)).item()

def fpr(pred_bin, target, eps=1e-6):
    fp = (pred_bin * (1 - target)).sum()
    n  = (1 - target).sum()
    return (fp / (n + eps)).item()


def evaluate(args):
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    # ----- Model -----
    model = SAMViT_UNet(args.sam_ckpt, args.model_type).to(device)
    state = torch.load(args.weights, map_location=device)
    model.load_state_dict(state, strict=False)
    model.eval()

    # ----- Data -----
    tfm = T.Compose([T.Resize((args.height, args.width)), T.ToTensor()])
    ds  = CervicalSpineDataset(args.images, args.labels, transform=tfm)
    # Batch size 1 recommended so we can map filenames cleanly
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.num_workers)

    # ----- Evaluation -----
    results = []
    thr = float(args.threshold)

    with torch.no_grad():
        for idx, (img, mask) in enumerate(loader):
            img, mask = img.to(device), mask.to(device)
            pred = model(img)
            pred_bin = (pred > thr).float()

            # filename from underlying dataset (aligned order; batch_size=1)
            fname = ds.image_filenames[idx]

            results.append({
                "Filename": fname,
                "Dice": dice(pred_bin, mask).item(),
                "IoU": iou(pred_bin, mask).item(),
                "Precision": precision(pred_bin, mask).item(),
                "Recall": recall(pred_bin, mask).item(),
                "F1": f1_score(pred_bin, mask).item(),
                "SSIM": ssim_score(pred_bin, mask),
                "HD95": hd95_score(pred_bin.squeeze(), mask.squeeze()),
                "VS": vs(pred_bin, mask).item(),
                "TPR": tpr(pred_bin, mask),
                "FPR": fpr(pred_bin, mask),
                "MAE": mae(pred, mask),
                "Accuracy": accuracy(pred_bin, mask),
            })

    df = pd.DataFrame(results)

    # optional per-image CSV
    if args.out_csv:
        os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
        df.to_csv(args.out_csv, index=False)
        print(f"[saved] per-image CSV -> {args.out_csv}")

    # ----- Write MEAN + BEST summary -----
    os.makedirs(os.path.dirname(args.out_txt), exist_ok=True)
    with open(args.out_txt, "w") as f:
        f.write("=== MEAN METRICS ACROSS VALIDATION/TEST IMAGES ===\n")
        for col in [c for c in df.columns if c != "Filename"]:
            f.write(f"{col}: {df[col].mean():.4f}\n")

        f.write("\n=== BEST (PERFORMANCE) METRICS AND CORRESPONDING IMAGES ===\n")
        # metrics where higher is better
        maximize = ["Dice", "IoU", "Precision", "Recall", "F1", "SSIM", "VS", "Accuracy", "TPR"]
        for col in maximize:
            best_row = df.loc[df[col].idxmax()]
            f.write(f"{col}: {best_row[col]:.4f} (Image: {best_row['Filename']})\n")

        # metrics where lower is better
        minimize = ["HD95", "FPR", "MAE"]
        for col in minimize:
            # handle NaNs in HD95 (when either mask has no positives)
            valid = df[col].dropna()
            if len(valid) == 0:
                f.write(f"{col}: n/a (no valid samples)\n")
                continue
            best_idx = valid.idxmin()
            best_row = df.loc[best_idx]
            f.write(f"{col}: {best_row[col]:.4f} (Image: {best_row['Filename']})\n")

    print(f"[saved] summary -> {args.out_txt}")


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate hybrid model: mean + best metrics")
    # Model
    ap.add_argument("--sam-ckpt", required=True, help="Path to SAM ViT-B checkpoint .pth")
    ap.add_argument("--model-type", default="vit_b")
    ap.add_argument("--weights", required=True, help="Path to trained model weights .pth")

    # Data
    ap.add_argument("--images", required=True, help="Folder with images")
    ap.add_argument("--labels", required=True, help="Folder with masks (aligned and same count)")
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--width",  type=int, default=1024)
    ap.add_argument("--num-workers", type=int, default=2)

    # Inference
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--device", default="", help='e.g., "cuda:0", "cpu"; empty = auto')

    # Outputs
    ap.add_argument("--out-txt", required=True, help="Path to summary TXT (means + bests)")
    ap.add_argument("--out-csv", default="", help="Optional per-image CSV path")

    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)