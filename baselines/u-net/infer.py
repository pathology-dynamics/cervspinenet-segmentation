import os, sys, argparse, cv2, torch, numpy as np
import torchvision.transforms as T

THIS_DIR = os.path.dirname(__file__)
if THIS_DIR not in sys.path:
    sys.path.append(THIS_DIR)

from model import UNet

def main():
    ap = argparse.ArgumentParser(description="U-Net single-image inference")
    ap.add_argument("--checkpoint", required=True, help="Path to unet .pth")
    ap.add_argument("--image", required=True, help="Path to input image (png)")
    ap.add_argument("--out-mask", required=True, help="Path to save predicted binary mask (png)")
    ap.add_argument("--resize", type=int, nargs=2, default=[256, 256], metavar=("W","H"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--device", default="", help="cuda, cuda:0 or cpu (auto if empty)")
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"[device] {device}")

    # Load model
    model = UNet().to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # Read grayscale image
    img_gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        raise FileNotFoundError(args.image)
    H0, W0 = img_gray.shape[:2]

    # Preprocess: ToTensor then Resize to training size
    to_tensor = T.Compose([T.ToTensor(), T.Resize(tuple(args.resize))])
    img_t = to_tensor(img_gray).unsqueeze(0).to(device)  # [1,1,H,W]

    with torch.no_grad():
        pred = model(img_t)                             # [1,1,h,w]
        pred_bin = (pred > args.threshold).float()      # binary at resized resolution
        mask_resized = pred_bin.squeeze().cpu().numpy().astype(np.uint8)

    # Back to original size
    mask_full = cv2.resize(mask_resized, (W0, H0), interpolation=cv2.INTER_NEAREST)
    os.makedirs(os.path.dirname(args.out_mask), exist_ok=True)
    cv2.imwrite(args.out_mask, (mask_full * 255).astype(np.uint8))
    print(f"[done] Saved mask -> {args.out_mask}")

if __name__ == "__main__":
    main()
