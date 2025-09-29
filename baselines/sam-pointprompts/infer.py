import os
import argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms as T
from segment_anything import sam_model_registry
from prompts import get_center_point_prompt

def load_sam(model_path, model_type="vit_b", device="cuda:0"):
    sam = sam_model_registry[model_type](checkpoint=None).to(device)
    state = torch.load(model_path, map_location=device)
    sam.load_state_dict(state, strict=True)
    sam.eval()
    return sam

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--image_path", required=True)
    ap.add_argument("--save_mask_path", required=True)
    ap.add_argument("--model_type", default="vit_b")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resize", type=int, nargs=2, default=[1024, 1024])
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    sam = load_sam(args.model_path, model_type=args.model_type, device=device)

    # Read input
    bgr = cv2.imread(args.image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {args.image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H0, W0 = rgb.shape[:2]

    transform = T.Compose([T.ToPILImage(), T.Resize(tuple(args.resize)), T.ToTensor()])
    img_t = transform(rgb).unsqueeze(0).to(device)  # [1,3,H,W]

    with torch.no_grad():
        # image embedding
        image_embeddings = sam.image_encoder(img_t)

        # center point prompt
        point, label = get_center_point_prompt((img_t.shape[-2], img_t.shape[-1]), device)
        sparse, dense = sam.prompt_encoder(points=(point.unsqueeze(0), label), boxes=None, masks=None)

        low_res, _ = sam.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False
        )
        prob = torch.sigmoid(low_res)
        prob = F.interpolate(prob, size=(img_t.shape[-2], img_t.shape[-1]),
                             mode="bilinear", align_corners=False)

    bin_1024 = (prob > args.threshold).float().squeeze().cpu().numpy().astype(np.uint8)
    bin_full = cv2.resize(bin_1024, (W0, H0), interpolation=cv2.INTER_NEAREST)

    os.makedirs(os.path.dirname(args.save_mask_path), exist_ok=True)
    cv2.imwrite(args.save_mask_path, (bin_full * 255).astype(np.uint8))
    print(f"Saved binary mask to: {args.save_mask_path}")

if __name__ == "__main__":
    main()
