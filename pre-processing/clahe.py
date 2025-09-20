#CLAHE script to enhance the contrast of training images

import os
import sys
import cv2
import argparse
from pathlib import Path
from typing import Tuple

VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def is_image_file(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in VALID_EXTS

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def clahe_grayscale(img_gray, clip_limit: float, tile_grid: Tuple[int, int]):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(img_gray)

def clahe_color(img_bgr, clip_limit: float, tile_grid: Tuple[int, int]):
    # BGR -> LAB, equalize L, LAB -> BGR
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid).apply(l)
    lab_eq = cv2.merge([l_eq, a, b])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

def process_image(src: Path, dst: Path, clip_limit: float, tile_grid: Tuple[int, int]) -> bool:
    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"[warn] could not read: {src}", file=sys.stderr)
        return False

    if img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
        out = clahe_grayscale(img if img.ndim == 2 else img[..., 0], clip_limit, tile_grid)
    else:
        out = clahe_color(img, clip_limit, tile_grid)

    ensure_dir(dst.parent)
    ok = cv2.imwrite(str(dst), out)
    if not ok:
        print(f"[warn] failed to write: {dst}", file=sys.stderr)
    return ok

def main():
    ap = argparse.ArgumentParser(description="CLAHE pre-processing for training images.")
    ap.add_argument("--in-dir",  default="data/train/images", help="Input images directory (default: data/train/images)")
    ap.add_argument("--out-dir", default="pre-processing/clahe", help="Output directory (default: pre-processing/clahe)")
    ap.add_argument("--clip-limit", type=float, default=2.0, help="CLAHE clip limit (default: 2.0)")
    ap.add_argument("--tile-grid",  type=int, nargs=2, default=[8, 8], metavar=("TILE_W","TILE_H"),
                    help="CLAHE tile grid size (default: 8 8)")
    args = ap.parse_args()

    in_dir  = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    if not in_dir.is_dir():
        sys.exit(f"[error] input directory not found: {in_dir}")

    ensure_dir(out_dir)
    images = [p for p in sorted(in_dir.iterdir()) if is_image_file(p)]
    if not images:
        sys.exit(f"[error] no images found in {in_dir} with extensions: {sorted(VALID_EXTS)}")

    tile_grid = (int(args.tile_grid[0]), int(args.tile_grid[1]))
    print(f"[info] input:  {in_dir}")
    print(f"[info] output: {out_dir}")
    print(f"[info] images: {len(images)}")
    print(f"[info] CLAHE:  clip_limit={args.clip_limit}, tile_grid={tile_grid}")

    ok, fail = 0, 0
    for p in images:
        dst = out_dir / p.name
        if process_image(p, dst, args.clip_limit, tile_grid):
            ok += 1
        else:
            fail += 1

    print(f"[done] wrote {ok} files. failures: {fail}")

if __name__ == "__main__":
    main()