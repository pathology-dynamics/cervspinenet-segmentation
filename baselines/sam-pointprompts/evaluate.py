import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from segment_anything import sam_model_registry
from dataset import CervicalSpineDataset
from prompts import get_point_prompt_from_mask
from metrics import (
    dice_coefficient, iou_score, precision, recall, f1_score,
    ssim_score, hd95_safe, volumetric_similarity
)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--model_path", required=True, help="Fine-tuned SAM checkpoint (.pth)")
    ap.add_argument("--model_type", default="vit_b")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resize", type=int, nargs=2, default=[1024, 1024])
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--out_txt", required=True)
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ds = CervicalSpineDataset(args.images, args.masks, resize=tuple(args.resize))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    sam = sam_model_registry[args.model_type](checkpoint=None).to(device)
    sam.load_state_dict(torch.load(args.model_path, map_location=device))
    sam.eval()

    rows = []
    dice_list, iou_list, prec_list, rec_list, f1_list = [], [], [], [], []
    ssim_list, hd_list, vs_list = [], [], []
    mae_list = []
    tp = fp = tn = fn = 0.0

    with torch.no_grad():
        for images, masks, names in loader:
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

            # Metrics
            d  = float(dice_coefficient(preds_bin, masks))
            j  = float(iou_score(preds_bin, masks))
            pr = float(precision(preds_bin, masks))
            rc = float(recall(preds_bin, masks))
            f1 = float(f1_score(preds_bin, masks))
            ss = float(ssim_score(preds_bin, masks))
            vv = float(volumetric_similarity(preds_bin, masks))
            hd = float(hd95_safe(preds_bin, masks))

            # MAE / confusion totals
            pred_flat = preds_bin.view(-1)
            mask_flat = masks.view(-1)
            mae = torch.abs(pred_flat - mask_flat).mean().item()
            tp += (pred_flat * mask_flat).sum().item()
            fn += ((1 - pred_flat) * mask_flat).sum().item()
            fp += (pred_flat * (1 - mask_flat)).sum().item()
            tn += ((1 - pred_flat) * (1 - mask_flat)).sum().item()

            # Collect
            dice_list.append(d); iou_list.append(j); prec_list.append(pr); rec_list.append(rc)
            f1_list.append(f1); ssim_list.append(ss); vs_list.append(vv); hd_list.append(hd)
            mae_list.append(mae)

            rows.append({
                "filename": names[0],
                "dice": d, "iou": j, "precision": pr, "recall": rc, "f1": f1,
                "ssim": ss, "hd95": hd, "vol_sim": vv, "mae": mae
            })

    # Per-image CSV
    import pandas as pd
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)

    # Summary
    summary = {
        "Best Dice": np.max(dice_list) if dice_list else 0.0,
        "Best IoU": np.max(iou_list) if iou_list else 0.0,
        "Best Precision": np.max(prec_list) if prec_list else 0.0,
        "Best Recall": np.max(rec_list) if rec_list else 0.0,
        "Best F1": np.max(f1_list) if f1_list else 0.0,
        "Best SSIM": np.max(ssim_list) if ssim_list else 0.0,
        "Best Volumetric Similarity": np.max(vs_list) if vs_list else 0.0,
        "Lowest HD95": np.nanmin(hd_list) if len(hd_list) else float("nan"),

        "Mean Dice": np.mean(dice_list) if dice_list else 0.0,
        "Mean IoU": np.mean(iou_list) if iou_list else 0.0,
        "Mean Precision": np.mean(prec_list) if prec_list else 0.0,
        "Mean Recall": np.mean(rec_list) if rec_list else 0.0,
        "Mean F1": np.mean(f1_list) if f1_list else 0.0,
        "Mean SSIM": np.mean(ssim_list) if ssim_list else 0.0,
        "Mean Volumetric Similarity": np.mean(vs_list) if vs_list else 0.0,
        "Mean HD95": np.nanmean(hd_list) if len(hd_list) else float("nan"),
        "TPR": tp / (tp + fn + 1e-8),
        "FPR": fp / (fp + tn + 1e-8),
        "Mean Absolute Error": np.mean(mae_list) if mae_list else 0.0
    }

    os.makedirs(os.path.dirname(args.out_txt), exist_ok=True)
    with open(args.out_txt, "w") as f:
        f.write("=== SAM (point-prompt) Test Metrics Summary ===\n")
        for k, v in summary.items():
            f.write(f"{k}: {v:.4f}\n")

    print(f"\nSaved per-image CSV: {args.out_csv}")
    print(f"Saved summary TXT:   {args.out_txt}")

if __name__ == "__main__":
    main()
