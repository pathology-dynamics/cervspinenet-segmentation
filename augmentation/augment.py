import os
import cv2
import math
import argparse
import random
import numpy as np
from typing import List, Tuple

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def list_images(img_dir: str, ext: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")) -> List[str]:
    return sorted([f for f in os.listdir(img_dir) if f.lower().endswith(ext)])

def rotate(img: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle_deg, 1.0)
    interp = cv2.INTER_LINEAR if img.ndim == 3 else cv2.INTER_NEAREST
    return cv2.warpAffine(img, M, (w, h), flags=interp, borderValue=0)

def rotate_mask(mask: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = mask.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle_deg, 1.0)
    return cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)

def translate(img: np.ndarray, tx: int, ty: int) -> np.ndarray:
    h, w = img.shape[:2]
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    interp = cv2.INTER_LINEAR if img.ndim == 3 else cv2.INTER_NEAREST
    return cv2.warpAffine(img, M, (w, h), flags=interp, borderValue=0)

def translate_mask(mask: np.ndarray, tx: int, ty: int) -> np.ndarray:
    h, w = mask.shape[:2]
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)

def read_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img

def read_mask(path: str) -> np.ndarray:
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    return m

def write_image(path: str, img: np.ndarray):
    ensure_dir(os.path.dirname(path))
    ok = cv2.imwrite(path, img)
    if not ok:
        raise IOError(f"Failed to write: {path}")

def base_stem(filename: str) -> str:
    return os.path.splitext(filename)[0]

def build_mask_name(stem: str, mask_suffix: str, ext: str = ".png") -> str:
    return f"{stem}{mask_suffix}{ext if ext.startswith('.') else '.'+ext}"

# ---------- main augmentation ----------
def augment_dataset(
    img_dir: str,
    mask_dir: str,
    out_img_dir: str,
    out_mask_dir: str,
    mask_suffix: str = "_mask",
    image_ext: str = ".png",
    copy_originals: bool = True,
    angles: List[int] = None,
    translations: List[int] = None,
    count_per_type: int = 80,
    seed: int = 42,
):
    random.seed(seed)
    np.random.seed(seed)

    ensure_dir(out_img_dir)
    ensure_dir(out_mask_dir)

    # Gather image files
    image_files = list_images(img_dir, (image_ext.lower(),))
    if len(image_files) == 0:
        raise RuntimeError(f"No images with extension {image_ext} found in {img_dir}")

    # Make sure masks exist
    for f in image_files:
        stem = base_stem(f)
        mask_name = build_mask_name(stem, mask_suffix, image_ext)
        mask_path = os.path.join(mask_dir, mask_name)
        if not os.path.isfile(mask_path):
            raise FileNotFoundError(f"Missing mask for {f}: expected {mask_path}")

    # Copy originals (optional)
    if copy_originals:
        for f in image_files:
            stem = base_stem(f)
            img = read_image(os.path.join(img_dir, f))
            mask = read_mask(os.path.join(mask_dir, build_mask_name(stem, mask_suffix, image_ext)))
            write_image(os.path.join(out_img_dir, f"{stem}{image_ext}"), img)
            write_image(os.path.join(out_mask_dir, f"{stem}{mask_suffix}{image_ext}"), mask)

    # Build augmentation plan
    aug_specs = []  # list of (type, params_dict)
    angles = angles or []           # e.g., [10, -10, 45, -45]
    translations = translations or []  # e.g., [10, -10]  (we'll pick tx,ty from this set)

    for a in angles:
        aug_specs.append(("rot", {"angle": int(a)}))
    if translations:
        aug_specs.append(("trans", {"choices": [int(v) for v in translations]}))

    if not aug_specs:
        print("[warn] No augmentations specified; only originals copied.")
        return

    # Create a balanced list of (filename, aug_spec) pairs
    pairs = []
    # distribute equally per augmentation spec
    # if total images < count_per_type, we'll cycle through
    for spec in aug_specs:
        needed = count_per_type
        idx = 0
        while needed > 0:
            f = image_files[idx % len(image_files)]
            pairs.append((f, spec))
            idx += 1
            needed += -1

    random.shuffle(pairs)

    # Apply augmentations
    for f, (kind, params) in pairs:
        stem = base_stem(f)
        img_path = os.path.join(img_dir, f)
        mask_path = os.path.join(mask_dir, build_mask_name(stem, mask_suffix, image_ext))

        img = read_image(img_path)
        mask = read_mask(mask_path)

        if kind == "rot":
            angle = params["angle"]
            img_aug = rotate(img, angle)
            mask_aug = rotate_mask(mask, angle)
            suffix = f"rot{angle:+d}".replace("+", "")  # e.g., rot10, rot-10
        elif kind == "trans":
            choices = params["choices"]
            tx = random.choice(choices)
            ty = random.choice(choices)
            img_aug = translate(img, tx, ty)
            mask_aug = translate_mask(mask, tx, ty)
            suffix = f"trans_tx{tx}_ty{ty}"
        else:
            raise ValueError(f"Unknown augmentation kind: {kind}")

        out_img_name = f"{stem}_{suffix}{image_ext}"
        out_mask_name = f"{stem}_{suffix}{mask_suffix}{image_ext}"

        write_image(os.path.join(out_img_dir, out_img_name), img_aug)
        write_image(os.path.join(out_mask_dir, out_mask_name), mask_aug)

    total_aug = len(pairs)
    total_orig = len(image_files) if copy_originals else 0
    print(f"Balanced augmentation complete: {total_orig} original + {total_aug} augmented = {total_orig + total_aug} images.")


# ---------- CLI ----------
def parse_args():
    ap = argparse.ArgumentParser(description="Balanced dataset augmentation for image/mask pairs.")
    ap.add_argument("--img-dir", required=True, help="Input images directory")
    ap.add_argument("--mask-dir", required=True, help="Input masks directory")
    ap.add_argument("--out-img-dir", required=True, help="Output images directory")
    ap.add_argument("--out-mask-dir", required=True, help="Output masks directory")

    ap.add_argument("--mask-suffix", default="_mask", help="Suffix between stem and extension for mask files (default: _mask)")
    ap.add_argument("--image-ext", default=".png", help="Image extension to read/write (default: .png)")
    ap.add_argument("--no-copy-originals", action="store_true", help="Do not copy originals to output")

    ap.add_argument("--angles", type=int, nargs="*", default=[10, -10, 45, -45], help="Rotation angles in degrees")
    ap.add_argument("--translations", type=int, nargs="*", default=[10, -10], help="Translation pixel choices (tx,ty sampled from this set)")
    ap.add_argument("--count-per-type", type=int, default=80, help="How many images to generate per augmentation type")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")

    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()
    augment_dataset(
        img_dir=args.img_dir,
        mask_dir=args.mask_dir,
        out_img_dir=args.out_img_dir,
        out_mask_dir=args.out_mask_dir,
        mask_suffix=args.mask_suffix,
        image_ext=args.image_ext,
        copy_originals=not args.no_copy_originals,
        angles=args.angles,
        translations=args.translations,
        count_per_type=args.count_per_type,
        seed=args.seed,
    )
