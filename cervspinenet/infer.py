import os
import argparse
import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from .models import SAMViT_UNet

def load_image_rgb01(path: str) -> np.ndarray:
    """Read image with OpenCV, convert to RGB, return float32 in [0,1]."""
    img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return img_rgb

def to_tensor_3ch(img_rgb01: np.ndarray) -> torch.Tensor:
    """HxWx3 [0,1] -> 1x3xHxW float tensor."""
    return torch.from_numpy(img_rgb01).permute(2, 0, 1).unsqueeze(0).float()


def save_binary_mask(mask01: np.ndarray, path: str) -> None:
    """Save binary mask in {0,255} uint8 PNG."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, (mask01 * 255).astype(np.uint8))


def save_prob_map(prob01: np.ndarray, path: str) -> None:
    """Optionally save probability map as 16-bit PNG (scaled to 0..65535) or .npy."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        np.save(path, prob01.astype(np.float32))
    else:
        prob16 = np.clip(prob01 * 65535.0, 0, 65535).astype(np.uint16)
        cv2.imwrite(path, prob16)


def infer_single(args):
    # ----- device -----
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    # ----- model -----
    model = SAMViT_UNet(args.sam_ckpt, args.model_type).to(device)
    state = torch.load(args.weights, map_location=device)
    model.load_state_dict(state, strict=False)
    model.eval()

    # ----- image -----
    img_rgb01 = load_image_rgb01(args.image)
    H, W = img_rgb01.shape[:2]

    # Resize to model input size
    target_size = (args.width, args.height)
    img_resized = cv2.resize(img_rgb01, target_size, interpolation=cv2.INTER_AREA)
    inp = to_tensor_3ch(img_resized).to(device)

    # ----- inference -----
    with torch.no_grad():
        pred = model(inp)               # 1x1xH'xW'
        prob_rs = pred[0, 0].detach().cpu().numpy().astype(np.float32)

    # Resize probabilities back to original size
    prob01 = cv2.resize(prob_rs, (W, H), interpolation=cv2.INTER_LINEAR)
    pred01 = (prob01 >= float(args.threshold)).astype(np.float32)

    # ----- save outputs -----
    save_binary_mask(pred01, args.out_mask)
    print(f"[saved] binary mask -> {args.out_mask}")

    if args.out_prob:
        save_prob_map(prob01, args.out_prob)
        print(f"[saved] prob map -> {args.out_prob}")

    return 0

def parse_args():
    ap = argparse.ArgumentParser(description="Single-image inference for Hybrid SAM ViT-B + U-Net decoder")
    # Model
    ap.add_argument("--sam-ckpt", required=True, help="Path to SAM ViT-B checkpoint .pth")
    ap.add_argument("--model-type", default="vit_b", help="SAM model type (default: vit_b)")
    ap.add_argument("--weights", required=True, help="Path to trained hybrid model weights .pth")

    # Data
    ap.add_argument("--image", required=True, help="Path to input image")
    ap.add_argument("--height", type=int, default=1024, help="Model input height")
    ap.add_argument("--width",  type=int, default=1024, help="Model input width")

    # Inference
    ap.add_argument("--threshold", type=float, default=0.5, help="Binarization threshold on probability map")
    ap.add_argument("--device", default="", help='e.g., "cuda:0" or "cpu"; empty = auto')

    # Outputs
    ap.add_argument("--out-mask", required=True, help="Path to save binary mask PNG (0/255)")
    ap.add_argument("--out-prob", default="", help="Optional: path to save probability map (.png or .npy)")

    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(infer_single(args))
