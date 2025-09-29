#!/usr/bin/env python3
# baseline/deeplabv3+/infer.py
import os, sys, argparse, cv2, numpy as np, torch

THIS_DIR = os.path.dirname(__file__)
if THIS_DIR not in sys.path:
    sys.path.append(THIS_DIR)

from model import build_model

def read_rgb01(path):
    img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

def to_tensor_3ch(img_rgb01):
    return torch.from_numpy(img_rgb01).permute(2,0,1).unsqueeze(0).float()

def save_binary_mask(mask01, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, (mask01 * 255).astype(np.uint8))

def main():
    ap = argparse.ArgumentParser(description="Single-image inference (DeepLabV3+).")
    ap.add_argument("--image", required=True, help="Path to input image (.png/.jpg)")
    ap.add_argument("--checkpoint", required=True, help="Path to model .pth")
    ap.add_argument("--out-mask", required=True, help="Where to save binary mask (PNG)")
    ap.add_argument("--encoder-name", default="resnet50")
    ap.add_argument("--resize", type=int, nargs=2, default=[512,512], metavar=("W","H"),
                    help="Model input size used during training")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--device", default="")
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.encoder_name, None, 3, 1).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        img_rgb01 = read_rgb01(args.image)           # HxWx3 in [0,1]
        H, W = img_rgb01.shape[:2]
        img_resized = cv2.resize(img_rgb01, tuple(args.resize), interpolation=cv2.INTER_AREA)
        inp = to_tensor_3ch(img_resized).to(device)

        logits = model(inp)
        probs  = torch.sigmoid(logits)[0,0].cpu().numpy()  # [H_in,W_in] in [0,1]
        pred_rs = (probs >= args.threshold).astype(np.float32)
        pred = cv2.resize(pred_rs, (W, H), interpolation=cv2.INTER_NEAREST).astype(np.float32)

    save_binary_mask(pred, args.out_mask)
    print(f"[done] Saved predicted mask -> {args.out_mask}")

if __name__ == "__main__":
    main()
