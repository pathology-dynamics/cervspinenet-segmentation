import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
import torchvision.transforms as T

from piq import SSIMLoss

from .models import SAMViT_UNet
from .losses import DiceLoss, FocalTverskyLoss, HausdorffDTLoss
from .metrics import dice, iou, precision, recall, f1_score, ssim_score, hd95_score, vs
from .dataloader import CervicalSpineDataset
from torch.utils.data import DataLoader


def combined_loss_builder():
    dice_loss = DiceLoss()
    focal_tversky_loss = FocalTverskyLoss()
    hausdorff_dt_loss = HausdorffDTLoss()
    ssim_loss = SSIMLoss(data_range=1.0)

    def loss_fn(pred, target):
        return (
            0.5 * dice_loss(pred, target) +
            0.3 * focal_tversky_loss(pred, target) +
            0.1 * hausdorff_dt_loss(pred, target) +
            0.1 * ssim_loss(pred, target)
        )
    return loss_fn


def main(args):
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    # Model
    model = SAMViT_UNet(args.sam_ckpt, args.model_type).to(device)

    # Unfreeze encoder (as in your code)
    for p in model.encoder.parameters():
        p.requires_grad = True

    # Optimizer with differential LR
    optimizer = optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": args.lr_encoder},  # slower
            {"params": model.decoder.parameters(), "lr": args.lr_decoder},  # faster
        ],
        weight_decay=args.weight_decay,
    )

    # Data
    tfm = T.Compose([T.Resize((args.height, args.width)), T.ToTensor()])

    train_ds = CervicalSpineDataset(args.train_images, args.train_labels, tfm)
    val_ds   = CervicalSpineDataset(args.val_images, args.val_labels, tfm)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=1, shuffle=False,
                              num_workers=max(1, args.num_workers // 2), pin_memory=True)

    # Loss
    loss_fn = combined_loss_builder()
    metrics_log = []

    # Train
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, total_dice = 0.0, 0.0
        for img, mask in train_loader:
            img, mask = img.to(device), mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(img)
            loss = loss_fn(pred, mask)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_dice += dice((pred > 0.5).float(), mask).item()

        # Validate
        model.eval()
        d_list, i_list, p_list, r_list, f1_list, ssim_list, hd_list, vs_list = [], [], [], [], [], [], [], []

        with torch.no_grad():
            for img, mask in val_loader:
                img, mask = img.to(device), mask.to(device)
                pred = model(img)
                pred_bin = (pred > 0.5).float()

                d_list.append(dice(pred_bin, mask).item())
                i_list.append(iou(pred_bin, mask).item())
                p_list.append(precision(pred_bin, mask).item())
                r_list.append(recall(pred_bin, mask).item())
                f1_list.append(f1_score(pred_bin, mask).item())
                ssim_list.append(ssim_score(pred_bin, mask))
                hd_list.append(hd95_score(pred_bin.squeeze(), mask.squeeze()))
                vs_list.append(vs(pred_bin, mask).item())

        log_row = {
            "Epoch": epoch,
            "Loss": total_loss / max(1, len(train_loader)),
            "Dice": float(np.mean(d_list)),
            "IoU": float(np.mean(i_list)),
            "Precision": float(np.mean(p_list)),
            "Recall": float(np.mean(r_list)),
            "F1": float(np.mean(f1_list)),
            "SSIM": float(np.mean(ssim_list)),
            "HD95": float(np.nanmean(hd_list)),
            "VS": float(np.mean(vs_list)),
        }
        metrics_log.append(log_row)

        print(
            f"Epoch {epoch:02d} | "
            f"Loss {log_row['Loss']:.4f} | Dice {log_row['Dice']:.4f} | HD95 {log_row['HD95']:.2f}"
        )

    # Save outputs
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_ckpt), exist_ok=True)
    pd.DataFrame(metrics_log).to_csv(args.out_csv, index=False)
    torch.save(model.state_dict(), args.out_ckpt)
    print(f"[saved] metrics -> {args.out_csv}")
    print(f"[saved] weights -> {args.out_ckpt}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train hybrid SAM-ViT-B + U-Net decoder model")
    ap.add_argument("--sam-ckpt", required=True, help="Path to SAM ViT-B checkpoint .pth")
    ap.add_argument("--model-type", default="vit_b")

    ap.add_argument("--train-images", required=True)
    ap.add_argument("--train-labels", required=True)
    ap.add_argument("--val-images", required=True)
    ap.add_argument("--val-labels", required=True)

    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--width",  type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=4)

    ap.add_argument("--lr-encoder", type=float, default=1e-6)
    ap.add_argument("--lr-decoder", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-2)

    ap.add_argument("--device", default="", help='e.g., "cuda:0", "cpu"; empty = auto')
    ap.add_argument("--out-csv", required=True, help="Where to save metrics CSV")
    ap.add_argument("--out-ckpt", required=True, help="Where to save model weights .pth")

    args = ap.parse_args()
    main(args)
