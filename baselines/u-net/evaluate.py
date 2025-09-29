import os
import sys
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Make local imports work even though folder name has a hyphen
THIS_DIR = os.path.dirname(__file__)
if THIS_DIR not in sys.path:
    sys.path.append(THIS_DIR)

from dataset import CervicalDataset          # expects (images_dir, masks_dir, size=(W,H))
from model import UNet
from metrics import (
    dice_score,
    iou_score,
    volumetric_similarity,
    ssim_score,
    hd95_safe,
)

def parse_args():
    ap = argparse.ArgumentParser(
        description="Evaluate U-Net: per-image metrics CSV + best/mean summary TXT"
    )
    ap.add_argument("--images", required=True, help="Path to test images directory")
    ap.add_argument("--masks", required=True, help="Path to test masks directory")
    ap.add_argument("--checkpoint", required=True, help="Path to U-Net weights (.pth)")
    ap.add_argument("--resize", type=int, nargs=2, default=[256, 256], metavar=("W", "H"),
                    help="Resize used for evaluation (must match training). Default: 256 256")
    ap.add_argument("--threshold", type=float, default=0.5, help="Mask binarization threshold")
    ap.add_argument("--device", default="", help="cuda, cuda:0 or cpu (auto if empty)")
    ap.add_argument("--batch_size", type=int, default=1, help="Batch size (leave 1 for strict per-image logging)")
    ap.add_argument("--num_workers", type=int, default=2, help="DataLoader workers")
    ap.add_argument("--out_csv", default="outputs/unet/per_image_metrics.csv", help="CSV output path")
    ap.add_argument("--out_summary", default="outputs/unet/test_summary.txt", help="Summary TXT output path")
    return ap.parse_args()

def main():
    args = parse_args()

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"[device] {device}")

    # Dataset & loader (order preserved; no shuffle so names align)
    ds = CervicalDataset(args.images, args.masks, size=tuple(args.resize))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    num_workers=args.num_workers, pin_memory=True)

    # Model
    model = UNet().to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # Prepare outputs
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_summary), exist_ok=True)

    names = []
    dice_list, iou_list, ssim_list, hd95_list, vs_list = [], [], [], [], []

    # CSV header
    with open(args.out_csv, "w") as fcsv:
        fcsv.write("Image,Dice,IoU,SSIM,HD95,VolumetricSimilarity\n")

        with torch.no_grad():
            idx_global = 0
            for images, masks in tqdm(dl, desc="Per-image eval"):
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)

                preds = model(images)                 # Bx1xHxW (sigmoid already in model forward in your setup)
                preds_bin = (preds > args.threshold).float()

                # Iterate per sample (batch may be >1)
                bsz = preds_bin.shape[0]
                for bi in range(bsz):
                    pred_i = preds_bin[bi:bi+1]
                    mask_i = masks[bi:bi+1]

                    d  = float(dice_score(pred_i, mask_i))
                    j  = float(iou_score(pred_i, mask_i))
                    s  = float(ssim_score(pred_i, mask_i))
                    hd = float(hd95_safe(pred_i, mask_i))
                    v  = float(volumetric_similarity(pred_i, mask_i))

                    # Recover filename from dataset order
                    img_name = os.path.basename(ds.img_paths[idx_global])
                    idx_global += 1

                    names.append(img_name)
                    dice_list.append(d)
                    iou_list.append(j)
                    ssim_list.append(s)
                    hd95_list.append(hd)
                    vs_list.append(v)

                    fcsv.write(f"{img_name},{d:.4f},{j:.4f},{s:.4f},{hd:.4f},{v:.4f}\n")

    # Compute best/mean summary
    dice_arr = np.array(dice_list, dtype=float)
    iou_arr  = np.array(iou_list, dtype=float)
    ssim_arr = np.array(ssim_list, dtype=float)
    vs_arr   = np.array(vs_list, dtype=float)
    hd_arr   = np.array(hd95_list, dtype=float)  # may contain NaN

    def safe_idx_of_max(x):
        if x.size == 0:
            return None
        return int(np.nanargmax(x))

    def safe_idx_of_min(x):
        if x.size == 0:
            return None
        return int(np.nanargmin(x))

    best_dice_idx = safe_idx_of_max(dice_arr)
    best_iou_idx  = safe_idx_of_max(iou_arr)
    best_ssim_idx = safe_idx_of_max(ssim_arr)
    best_vs_idx   = safe_idx_of_max(vs_arr)
    best_hd_idx   = safe_idx_of_min(hd_arr)

    # Means (use nanmean for HD95)
    mean_dice = float(np.nanmean(dice_arr)) if dice_arr.size else 0.0
    mean_iou  = float(np.nanmean(iou_arr))  if iou_arr.size else 0.0
    mean_ssim = float(np.nanmean(ssim_arr)) if ssim_arr.size else 0.0
    mean_vs   = float(np.nanmean(vs_arr))   if vs_arr.size else 0.0
    mean_hd   = float(np.nanmean(hd_arr))   if hd_arr.size else float("nan")

    # Write TXT summary
    with open(args.out_summary, "w") as ftxt:
        ftxt.write("=== U-Net Test Set Evaluation Summary ===\n\n")
        if best_dice_idx is not None:
            ftxt.write(f"Best Dice: {dice_arr[best_dice_idx]:.4f} (Image: {names[best_dice_idx]})\n")
        if best_iou_idx is not None:
            ftxt.write(f"Best IoU: {iou_arr[best_iou_idx]:.4f} (Image: {names[best_iou_idx]})\n")
        if best_ssim_idx is not None:
            ftxt.write(f"Best SSIM: {ssim_arr[best_ssim_idx]:.4f} (Image: {names[best_ssim_idx]})\n")
        if best_vs_idx is not None:
            ftxt.write(f"Best Volumetric Similarity: {vs_arr[best_vs_idx]:.4f} (Image: {names[best_vs_idx]})\n")
        if best_hd_idx is not None:
            ftxt.write(f"Lowest HD95: {hd_arr[best_hd_idx]:.4f} (Image: {names[best_hd_idx]})\n")

        ftxt.write("\n--- Means across test images ---\n")
        ftxt.write(f"Mean Dice: {mean_dice:.4f}\n")
        ftxt.write(f"Mean IoU: {mean_iou:.4f}\n")
        ftxt.write(f"Mean SSIM: {mean_ssim:.4f}\n")
        ftxt.write(f"Mean Volumetric Similarity: {mean_vs:.4f}\n")
        ftxt.write(f"Mean HD95: {mean_hd:.4f}\n")

    print(f"[done] CSV saved to   : {args.out_csv}")
    print(f"[done] Summary saved to: {args.out_summary}")


if __name__ == "__main__":
    main()