import os, sys, argparse, numpy as np, torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Allow local imports despite '+' in folder name
THIS_DIR = os.path.dirname(__file__)
if THIS_DIR not in sys.path:
    sys.path.append(THIS_DIR)

from dataset import SegmentationDataset
from model import build_model
from metrics import dice_score, iou_score, ssim_score, hd95_safe, volumetric_similarity


def main():
    ap = argparse.ArgumentParser(description="Evaluate DeepLabV3+ (best & mean metrics on test set).")
    # Data
    ap.add_argument("--images", required=True, help="Path to test images directory")
    ap.add_argument("--masks",  required=True, help="Path to test masks directory")
    ap.add_argument("--resize", type=int, nargs=2, default=[512, 512], metavar=("W","H"),
                    help="Resize applied before inference (must match training size)")
    # Model
    ap.add_argument("--checkpoint", required=True, help="Path to .pth weights")
    ap.add_argument("--encoder-name", default="resnet50")
    ap.add_argument("--threshold", type=float, default=0.5, help="Sigmoid threshold for binarization")
    # Runtime
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="", help="e.g., cuda, cuda:0, or cpu (auto if empty)")
    # Output
    ap.add_argument("--out", default="outputs/deeplabv3plus/test_best_mean.txt",
                    help="Where to save the summary .txt")
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"[device] {device}")

    # Dataset / Loader
    ds = SegmentationDataset(args.images, args.masks, resize=tuple(args.resize))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    num_workers=args.num_workers, pin_memory=True)

    # Model
    model = build_model(encoder_name=args.encoder_name,
                        encoder_weights=None, in_channels=3, classes=1).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # Metric accumulators
    dice_list, iou_list, ssim_list, hd_list, vs_list = [], [], [], [], []

    with torch.no_grad():
        for images, masks in tqdm(dl, desc="Evaluating"):
            images = images.to(device, non_blocking=True)
            masks  = masks.to(device,  non_blocking=True)

            logits = model(images)                    # Bx1xHxW (logits)
            probs  = torch.sigmoid(logits)            # [0,1]
            preds  = (probs > args.threshold).float() # binary

            dice_list.append(float(dice_score(preds, masks)))
            iou_list.append(float(iou_score(preds, masks)))
            ssim_list.append(float(ssim_score(preds, masks)))
            hd_list.append(float(hd95_safe(preds, masks)))
            vs_list.append(float(volumetric_similarity(preds, masks)))

    # ===== Best metrics =====
    best_dice = np.max(dice_list) if dice_list else 0.0
    best_iou  = np.max(iou_list)  if iou_list  else 0.0
    best_ssim = np.max(ssim_list) if ssim_list else 0.0
    best_vs   = np.max(vs_list)   if vs_list   else 0.0
    lowest_hd = np.nanmin(hd_list) if len(hd_list) else float("nan")

    # ===== Mean metrics =====
    mean_dice = np.mean(dice_list) if dice_list else 0.0
    mean_iou  = np.mean(iou_list)  if iou_list  else 0.0
    mean_ssim = np.mean(ssim_list) if ssim_list else 0.0
    mean_vs   = np.mean(vs_list)   if vs_list   else 0.0
    mean_hd   = np.nanmean(hd_list) if len(hd_list) else float("nan")

    # Save
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("=== Test Set Evaluation Summary ===\n")
        f.write(f"Best Dice: {best_dice:.4f}\n")
        f.write(f"Best IoU: {best_iou:.4f}\n")
        f.write(f"Best SSIM: {best_ssim:.4f}\n")
        f.write(f"Best Volumetric Similarity: {best_vs:.4f}\n")
        f.write(f"Lowest HD95: {lowest_hd:.4f}\n\n")

        f.write(f"Mean Dice: {mean_dice:.4f}\n")
        f.write(f"Mean IoU: {mean_iou:.4f}\n")
        f.write(f"Mean SSIM: {mean_ssim:.4f}\n")
        f.write(f"Mean Volumetric Similarity: {mean_vs:.4f}\n")
        f.write(f"Mean HD95: {mean_hd:.4f}\n")

    print(f"[done] Saved summary -> {args.out}")


if __name__ == "__main__":
    main()
