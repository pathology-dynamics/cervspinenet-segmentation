# baseline/deeplabv3+/train.py
import os, sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# make local imports work even though folder name has '+'
THIS_DIR = os.path.dirname(__file__)
if THIS_DIR not in sys.path:
    sys.path.append(THIS_DIR)

from dataset import SegmentationDataset
from metrics import dice_score, iou_score, ssim_score, hd95_safe
from model import build_model

def save_error_vis(images, preds, masks, out_path):
    # only first item of the batch
    img = images[0].detach().cpu().permute(1,2,0).numpy()
    pred = preds[0].detach().cpu().squeeze().numpy().astype(np.uint8)
    gt   = masks[0].detach().cpu().squeeze().numpy().astype(np.uint8)

    error_map = np.zeros_like(gt, dtype=np.uint8)
    error_map[(gt==1)&(pred==0)] = 1  # FN
    error_map[(gt==0)&(pred==1)] = 2  # FP

    fig, axs = plt.subplots(1,4, figsize=(12,4))
    axs[0].imshow(img); axs[0].set_title("Input"); axs[0].axis("off")
    axs[1].imshow(gt, cmap="gray"); axs[1].set_title("GT"); axs[1].axis("off")
    axs[2].imshow(pred, cmap="gray"); axs[2].set_title("Pred"); axs[2].axis("off")
    axs[3].imshow(error_map, cmap="hot"); axs[3].set_title("Error"); axs[3].axis("off")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser(description="Train DeepLabV3+ baseline.")
    # data
    ap.add_argument("--train-images", required=True)
    ap.add_argument("--train-masks", required=True)
    ap.add_argument("--val-images",   required=True)
    ap.add_argument("--val-masks",    required=True)
    ap.add_argument("--mask-suffix", default="_mask")
    ap.add_argument("--resize", type=int, nargs=2, default=[512,512])
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--pin-memory", action="store_true", default=True)

    # model/opt
    ap.add_argument("--encoder-name", default="resnet50")
    ap.add_argument("--encoder-weights", default="imagenet")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--threshold", type=float, default=0.5)

    # runtime/output
    ap.add_argument("--device", default="")
    ap.add_argument("--out-dir", default="outputs/deeplabv3plus")
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    # datasets/loaders
    train_ds = SegmentationDataset(args.train_images, args.train_masks, resize=tuple(args.resize), mask_suffix=args.mask_suffix)
    val_ds   = SegmentationDataset(args.val_images,   args.val_masks,   resize=tuple(args.resize), mask_suffix=args.mask_suffix)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=args.pin_memory)
    val_loader   = DataLoader(val_ds, batch_size=1, shuffle=False,
                              num_workers=max(1, args.num_workers//2), pin_memory=args.pin_memory)

    # model/opt
    model = build_model(args.encoder_name, args.encoder_weights, in_channels=3, classes=1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    # outputs
    model_path_best = os.path.join(args.out_dir, "models", "deeplabv3plus_best.pth")
    error_dir = os.path.join(args.out_dir, "error_vis")
    summary_path = os.path.join(args.out_dir, "metrics", "final_evaluation_summary.txt")
    os.makedirs(os.path.dirname(model_path_best), exist_ok=True)
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    os.makedirs(error_dir, exist_ok=True)

    best_dice = 0.0
    mean_dice_hist, mean_iou_hist, mean_ssim_hist, mean_hd_hist = [], [], [], []

    for epoch in range(1, args.epochs+1):
        # ---- train ----
        model.train()
        train_correct = 0
        train_total = 0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]")
        for images, masks in train_bar:
            images = images.to(device, non_blocking=True)
            masks  = masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type=="cuda")):
                logits = model(images)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                preds = (torch.sigmoid(logits) > args.threshold).float()
                train_correct += (preds == masks).sum().item()
                train_total   += masks.numel()
            train_bar.set_postfix(loss=f"{loss.item():.4f}")

        # ---- validate ----
        model.eval()
        dice_list, iou_list, ssim_list, hd_list = [], [], [], []
        val_correct = val_total = 0
        TP = FP = TN = FN = 0
        total_error = 0

        with torch.no_grad():
            for i, (images, masks) in enumerate(tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [Val]")):
                images = images.to(device, non_blocking=True)
                masks  = masks.to(device, non_blocking=True)
                logits = model(images)
                probs  = torch.sigmoid(logits)
                preds  = (probs > args.threshold).float()

                dice = float(dice_score(preds, masks))
                iou  = float(iou_score(preds, masks))
                ssim_val = float(ssim_score(preds, masks))
                hd   = float(hd95_safe(preds, masks))

                dice_list.append(dice); iou_list.append(iou); ssim_list.append(ssim_val); hd_list.append(hd)

                pred_np = preds.detach().cpu().squeeze().numpy().astype(np.uint8)
                gt_np   = masks.detach().cpu().squeeze().numpy().astype(np.uint8)

                val_correct += np.sum(pred_np == gt_np)
                val_total   += gt_np.size
                TP += np.sum((gt_np == 1) & (pred_np == 1))
                TN += np.sum((gt_np == 0) & (pred_np == 0))
                FP += np.sum((gt_np == 0) & (pred_np == 1))
                FN += np.sum((gt_np == 1) & (pred_np == 0))
                total_error += np.sum(np.abs(gt_np - pred_np))

                if i == 0:
                    save_error_vis(images, preds, masks, os.path.join(error_dir, f"error_epoch_{epoch}.png"))

        mean_dice = float(np.mean(dice_list)) if dice_list else 0.0
        mean_iou  = float(np.mean(iou_list))  if iou_list  else 0.0
        mean_ssim = float(np.mean(ssim_list)) if ssim_list else 0.0
        mean_hd   = float(np.nanmean(hd_list)) if hd_list else float("nan")
        train_acc = train_correct / (train_total + 1e-8)
        val_acc   = val_correct / (val_total + 1e-8)
        TPR = TP / (TP + FN + 1e-8)
        FPR = FP / (FP + TN + 1e-8)
        mean_err = total_error / (val_total + 1e-8)

        mean_dice_hist.append(mean_dice)
        mean_iou_hist.append(mean_iou)
        mean_ssim_hist.append(mean_ssim)
        mean_hd_hist.append(mean_hd)

        if mean_dice > best_dice:
            best_dice = mean_dice
            torch.save(model.state_dict(), model_path_best)

        print(f"[Epoch {epoch}] "
              f"Dice {mean_dice:.4f} | IoU {mean_iou:.4f} | SSIM {mean_ssim:.4f} | HD95 {mean_hd:.4f} | "
              f"TrainAcc {train_acc*100:.2f}% | ValAcc {val_acc*100:.2f}% | TPR {TPR*100:.2f}% | FPR {FPR*100:.2f}% | "
              f"MeanErr {mean_err:.6f}")

    # ---- final summary ----
    best_iou  = max(mean_iou_hist) if mean_iou_hist else 0.0
    best_ssim = max(mean_ssim_hist) if mean_ssim_hist else 0.0
    lowest_hd = min([x for x in mean_hd_hist if not np.isnan(x)]) if mean_hd_hist else float("nan")

    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w") as f:
        f.write("\n=== Final Evaluation Summary ===\n")
        f.write(f"Best Dice: {best_dice:.4f}\n")
        f.write(f"Best IoU: {best_iou:.4f}\n")
        f.write(f"Best SSIM: {best_ssim:.4f}\n")
        f.write(f"Lowest HD95: {lowest_hd:.4f}\n\n")
        f.write(f"Mean Dice: {np.mean(mean_dice_hist):.4f}\n")
        f.write(f"Mean IoU: {np.mean(mean_iou_hist):.4f}\n")
        f.write(f"Mean SSIM: {np.mean(mean_ssim_hist):.4f}\n")
        f.write(f"Mean HD95: {np.nanmean(mean_hd_hist):.4f}\n")

    print(f"\n[done] Best model -> {model_path_best}")
    print(f"[done] Summary    -> {summary_path}")

if __name__ == "__main__":
    main()
