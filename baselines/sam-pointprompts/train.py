import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from segment_anything import sam_model_registry

from dataset import CervicalSpineDataset
from prompts import get_point_prompt_from_mask
from metrics import (
    dice_coefficient, iou_score, ssim_score, hd95_safe, volumetric_similarity,
    precision as prec_fn, recall as rec_fn, f1_score as f1_fn
)
from losses import FocalTverskyLoss, SSIMLoss

def evaluate(sam, loader, device):
    sam.eval()
    d = i = s = v = f1 = p = r = 0.0
    hd_vals = []
    n = 0
    with torch.no_grad():
        for images, masks, _ in loader:
            images, masks = images.to(device), masks.to(device)

            image_embeddings = sam.image_encoder(images)
            pts, labels = get_point_prompt_from_mask(masks)
            sparse, dense = sam.prompt_encoder(points=(pts, labels), boxes=None, masks=None)
            low_res, _ = sam.mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=sam.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=False
            )
            probs = torch.sigmoid(low_res)
            preds = F.interpolate(probs, size=masks.shape[-2:], mode="bilinear", align_corners=False)
            preds_bin = (preds > 0.5).float()

            d += float(dice_coefficient(preds_bin, masks))
            i += float(iou_score(preds_bin, masks))
            p += float(prec_fn(preds_bin, masks))
            r += float(rec_fn(preds_bin, masks))
            f1 += float(f1_fn(preds_bin, masks))
            s += float(ssim_score(preds_bin, masks))
            v += float(volumetric_similarity(preds_bin, masks))
            hd_vals.append(hd95_safe(preds_bin, masks))
            n += 1

    return {
        "Dice": d / max(n, 1),
        "IoU": i / max(n, 1),
        "Precision": p / max(n, 1),
        "Recall": r / max(n, 1),
        "F1": f1 / max(n, 1),
        "SSIM": s / max(n, 1),
        "VS": v / max(n, 1),
        "HD95": float(np.nanmean(hd_vals)) if len(hd_vals) else float("nan"),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_images", required=True)
    ap.add_argument("--train_masks", required=True)
    ap.add_argument("--val_images", required=True)
    ap.add_argument("--val_masks", required=True)
    ap.add_argument("--sam_checkpoint", required=True)
    ap.add_argument("--out_dir", default="./outputs/sam-point")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--resize", type=int, nargs=2, default=[1024, 1024])
    ap.add_argument("--model_type", default="vit_b")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "checkpoints"), exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Data
    train_ds = CervicalSpineDataset(args.train_images, args.train_masks, resize=tuple(args.resize))
    val_ds   = CervicalSpineDataset(args.val_images, args.val_masks, resize=tuple(args.resize))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=1, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    # Model
    sam = sam_model_registry[args.model_type](checkpoint=None).to(device)
    sam.load_state_dict(torch.load(args.sam_checkpoint, map_location=device))

    # Enable grads (you can adjust which modules to tune)
    for p in sam.image_encoder.parameters(): p.requires_grad = True
    for p in sam.prompt_encoder.parameters(): p.requires_grad = True
    for p in sam.mask_decoder.parameters():  p.requires_grad = True

    # Optimizer: by default train only mask_decoder for stability
    optimizer = optim.AdamW(sam.mask_decoder.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    tversky_loss = FocalTverskyLoss()
    ssim_loss = SSIMLoss()

    best_dice = 0.0
    ckpt_path = os.path.join(args.out_dir, "checkpoints", "sam_point_finetuned.pth")

    for epoch in range(1, args.epochs + 1):
        sam.train()
        running_loss = 0.0
        running_dice = 0.0

        for images, masks, _ in train_loader:
            images, masks = images.to(device), masks.to(device)

            optimizer.zero_grad(set_to_none=True)

            # Precompute image embeddings (grad off for speed; turn on if you want to finetune encoder)
            with torch.no_grad():
                image_embeddings = sam.image_encoder(images)

            # centroid point prompts from GT masks
            pts, labels = get_point_prompt_from_mask(masks)

            sparse, dense = sam.prompt_encoder(points=(pts, labels), boxes=None, masks=None)
            low_res, _ = sam.mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=sam.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=False
            )

            probs = torch.sigmoid(low_res)
            preds = nn.functional.interpolate(probs, size=masks.shape[-2:], mode="bilinear", align_corners=False)

            loss = tversky_loss(preds, masks) + ssim_loss(preds, masks)  # SSIM term has no grad
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            running_dice += float(dice_coefficient((preds > 0.5).float(), masks))

        # Epoch summary
        train_loss = running_loss / max(len(train_loader), 1)
        train_dice = running_dice / max(len(train_loader), 1)
        val_metrics = evaluate(sam, val_loader, device)

        print(f"[Epoch {epoch}/{args.epochs}] "
              f"Train Loss: {train_loss:.4f} | Train Dice: {train_dice:.4f} | "
              f"Val Dice: {val_metrics['Dice']:.4f} | IoU: {val_metrics['IoU']:.4f} | "
              f"SSIM: {val_metrics['SSIM']:.4f} | HD95: {val_metrics['HD95']:.4f} | VS: {val_metrics['VS']:.4f}")

        # Save best by Dice
        if val_metrics["Dice"] > best_dice:
            best_dice = val_metrics["Dice"]
            torch.save(sam.state_dict(), ckpt_path)

    print(f"\nTraining complete. Best Dice: {best_dice:.4f}")
    print(f"Best checkpoint saved to: {ckpt_path}")

if __name__ == "__main__":
    main()