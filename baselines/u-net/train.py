import os, sys, argparse, numpy as np, torch, pandas as pd, matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim

# Make local imports work despite "u-net" folder name
THIS_DIR = os.path.dirname(__file__)
if THIS_DIR not in sys.path:
    sys.path.append(THIS_DIR)

from dataset import CervicalDataset
from model import UNet
from metrics import dice_score, iou_score, volumetric_similarity, ssim_score, hd95_safe

def save_val_visuals(image_t, mask_t, pred_t, out_path):
    img  = (image_t.squeeze().cpu().numpy() * 255).astype(np.uint8)
    gt   = mask_t.squeeze().cpu().numpy()
    pred = pred_t.squeeze().cpu().numpy()
    err  = np.abs(gt - pred)

    fig, axs = plt.subplots(1, 4, figsize=(14, 4))
    axs[0].imshow(img,  cmap="gray"); axs[0].set_title("Input");     axs[0].axis("off")
    axs[1].imshow(gt,   cmap="gray"); axs[1].set_title("GT");        axs[1].axis("off")
    axs[2].imshow(pred, cmap="gray"); axs[2].set_title("Pred");      axs[2].axis("off")
    axs[3].imshow(err,  cmap="hot");  axs[3].set_title("Error");     axs[3].axis("off")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()

def main():
    ap = argparse.ArgumentParser(description="Train U-Net baseline")
    ap.add_argument("--train-images", required=True)
    ap.add_argument("--train-masks",  required=True)
    ap.add_argument("--val-images",   required=True)
    ap.add_argument("--val-masks",    required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--resize", type=int, nargs=2, default=[256, 256], metavar=("W","H"))
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--device", default="", help="cuda, cuda:0 or cpu (auto if empty)")
    ap.add_argument("--ckpt-out", default="outputs/unet/checkpoints/unet_best.pth")
    ap.add_argument("--metrics-csv", default="outputs/unet/metrics/train_val_metrics.csv")
    ap.add_argument("--vis-dir", default="outputs/unet/val_visuals")
    ap.add_argument("--save-n-vis", type=int, default=3, help="save N validation visualizations per epoch")
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"[device] {device}")

    # Data
    tr_ds = CervicalDataset(args.train_images, args.train_masks, size=tuple(args.resize))
    va_ds = CervicalDataset(args.val_images,   args.val_masks,   size=tuple(args.resize))
    tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,  num_workers=4, pin_memory=True)
    va_dl = DataLoader(va_ds, batch_size=1,                shuffle=False, num_workers=2, pin_memory=True)

    # Model / loss / optim
    model = UNet().to(device)
    bce   = nn.BCELoss()
    opt   = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    os.makedirs(os.path.dirname(args.ckpt_out), exist_ok=True)
    os.makedirs(os.path.dirname(args.metrics_csv), exist_ok=True)
    os.makedirs(args.vis_dir, exist_ok=True)

    best_dice = -1.0
    logs = []

    for epoch in range(1, args.epochs + 1):
        # ----- Train -----
        model.train()
        running_loss = 0.0
        for img, mask in tqdm(tr_dl, desc=f"Epoch {epoch}/{args.epochs} [train]"):
            img, mask = img.to(device), mask.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(img)
            loss = bce(pred, mask)
            loss.backward()
            opt.step()
            running_loss += loss.item()

        # ----- Validate -----
        model.eval()
        dices, ious, ssims, hdists, vss = [], [], [], [], []
        with torch.no_grad():
            for i, (img, mask) in enumerate(tqdm(va_dl, desc=f"Epoch {epoch}/{args.epochs} [val]")):
                img, mask = img.to(device), mask.to(device)
                pred = model(img)
                pred_bin = (pred > 0.5).float()

                dices.append(float(dice_score(pred_bin, mask)))
                ious.append(float(iou_score(pred_bin, mask)))
                ssims.append(float(ssim_score(pred_bin, mask)))
                hdists.append(float(hd95_safe(pred_bin, mask)))
                vss.append(float(volumetric_similarity(pred_bin, mask)))

                if i < args.save_n_vis:
                    save_val_visuals(img[0], mask[0], pred_bin[0],
                        os.path.join(args.vis_dir, f"epoch{epoch}_sample{i+1}.png"))

        epoch_log = {
            "epoch": epoch,
            "loss": running_loss / max(1, len(tr_dl)),
            "dice": np.nanmean(dices),
            "iou":  np.nanmean(ious),
            "ssim": np.nanmean(ssims),
            "hd95": np.nanmean(hdists),
            "vs":   np.nanmean(vss),
        }
        logs.append(epoch_log)
        print(f"[epoch {epoch}] loss={epoch_log['loss']:.4f} dice={epoch_log['dice']:.4f} "
              f"iou={epoch_log['iou']:.4f} hd95={epoch_log['hd95']:.2f}")

        # Save best by Dice
        if epoch_log["dice"] > best_dice:
            best_dice = epoch_log["dice"]
            torch.save(model.state_dict(), args.ckpt_out)

        # Write CSV (append)
        import pandas as pd
        df = pd.DataFrame(logs)
        df.to_csv(args.metrics_csv, index=False)

    print(f"[done] Best model saved -> {args.ckpt_out}")
    print(f"[done] Metrics CSV -> {args.metrics_csv}")

if __name__ == "__main__":
    main()
