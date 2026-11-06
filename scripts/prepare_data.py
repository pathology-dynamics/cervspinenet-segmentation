#!/usr/bin/env python3
"""Download CervSpineNet-CSXA-500 and restore the original train/test folders.

Requires Python 3.10+; no external packages.

Examples:
    python scripts/prepare_data.py
    python scripts/prepare_data.py --output data --cache .dataset_cache
    python scripts/prepare_data.py --local-files C:/Users/me/Downloads/csxa

Expected archive names: images.zip, masks_binary.zip, splits.csv
Expected mask names: <original_image_stem>_mask.png
"""

import argparse
import csv
import json
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ZENODO_RECORD_ID = "23538718"
REQUIRED_FILES = ("images.zip", "masks_binary.zip", "splits.csv")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def get_record_files(record_id):
    url = f"https://zenodo.org/api/records/{record_id}"
    request = urllib.request.Request(url, headers={"User-Agent": "CervSpineNet-data-preparer/1.0"})
    with urllib.request.urlopen(request, timeout=45) as response:
        record = json.load(response)
    files = record.get("files", [])
    mapping = {}
    for item in files:
        key = item.get("key", "")
        # Zenodo API v2 records can have file keys containing subfolders.
        filename = PurePosixPath(key).name
        if filename in REQUIRED_FILES:
            link = (item.get("links") or {}).get("self")
            if link:
                if filename in mapping:
                    raise ValueError(f"Multiple files named {filename} in Zenodo record")
                mapping[filename] = link
    missing = set(REQUIRED_FILES) - mapping.keys()
    if missing:
        raise ValueError(f"Zenodo record {record_id} missing: {', '.join(sorted(missing))}")
    return mapping


def download(url, destination):
    print(f"Downloading {destination.name} ...")
    tmp = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "CervSpineNet-data-preparer/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=90) as source, tmp.open("wb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)


def archive_members(archive, label):
    """Map basename to member, ignoring folder structure inside a ZIP."""
    found = {}
    for member in archive.infolist():
        if member.is_dir():
            continue
        path = PurePosixPath(member.filename.replace("\\", "/"))
        if ".." in path.parts or path.is_absolute():
            raise ValueError(f"Unsafe archive entry: {member.filename}")
        filename = path.name
        if Path(filename).suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if filename in found:
            raise ValueError(f"Duplicate {label} filename across archive directories: {filename}")
        found[filename] = member
    return found


def split_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"filename", "split"}.issubset(reader.fieldnames):
            raise ValueError("splits.csv must contain 'filename' and 'split' columns")
        rows = [(r["filename"].strip(), r["split"].strip().lower()) for r in reader]
    if not rows:
        raise ValueError("splits.csv is empty")
    if any(not name or split not in {"train", "test"} for name, split in rows):
        raise ValueError("Every row requires a filename and split of 'train' or 'test'")
    names = [name for name, _ in rows]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate filenames in splits.csv")
    return rows


def write_member(archive, member, destination, overwrite):
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {destination}. Use --overwrite to replace files.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.name + ".part")
    try:
        with archive.open(member) as src, temp.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record-id", default=ZENODO_RECORD_ID, help="Zenodo version-specific record ID")
    parser.add_argument("--local-files", type=Path, help="Directory with already downloaded images.zip, masks_binary.zip and splits.csv")
    parser.add_argument("--output", type=Path, default=Path("data"), help="Destination root (default: data)")
    parser.add_argument("--cache", type=Path, default=Path(".dataset_cache"), help="Download cache (default: .dataset_cache)")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing existing train/test files")
    args = parser.parse_args()

    if args.local_files:
        source_dir = args.local_files
    else:
        source_dir = args.cache
        source_dir.mkdir(parents=True, exist_ok=True)
        missing = [name for name in REQUIRED_FILES if not (source_dir / name).is_file()]
        if missing:
            print(f"Fetching file links from Zenodo record {args.record_id} ...")
            links = get_record_files(args.record_id)
            for name in missing:
                download(links[name], source_dir / name)

    for name in REQUIRED_FILES:
        if not (source_dir / name).is_file():
            raise FileNotFoundError(f"Missing {name} in {source_dir}")

    rows = split_rows(source_dir / "splits.csv")
    with zipfile.ZipFile(source_dir / "images.zip") as image_zip, zipfile.ZipFile(source_dir / "masks_binary.zip") as mask_zip:
        images = archive_members(image_zip, "image")
        masks = archive_members(mask_zip, "mask")
        # The binary mask convention from the published dataset.
        expected = {name: f"{Path(name).stem}_mask.png" for name, _ in rows}
        missing_images = [name for name, _ in rows if name not in images]
        missing_masks = [name for name, _ in rows if expected[name] not in masks]
        extra_images = set(images) - {name for name, _ in rows}
        extra_masks = set(masks) - set(expected.values())
        if missing_images or missing_masks or extra_images or extra_masks:
            raise ValueError(
                "Archive/split mismatch:\n"
                f"  missing images: {missing_images[:10]}\n"
                f"  missing masks: {missing_masks[:10]}\n"
                f"  extra images: {sorted(extra_images)[:10]}\n"
                f"  extra masks: {sorted(extra_masks)[:10]}"
            )
        destinations = []
        for name, split in rows:
            destinations.append((image_zip, images[name], args.output / split / "images" / name))
            destinations.append((mask_zip, masks[expected[name]], args.output / split / "masks" / expected[name]))
        if not args.overwrite:
            existing = [str(dest) for _, _, dest in destinations if dest.exists()]
            if existing:
                raise FileExistsError(f"Found existing output (e.g. {existing[0]}). Choose a new --output or --overwrite")
        for archive, member, dest in destinations:
            write_member(archive, member, dest, args.overwrite)

    train_count = sum(split == "train" for _, split in rows)
    test_count = len(rows) - train_count
    print(f"Success: {len(rows)} image/mask pairs; train={train_count}, test={test_count}.")
    print(f"Output: {args.output.resolve()}")
    if (train_count, test_count) != (400, 100):
        print("NOTE: Counts differ from the published 400/100 split; verify splits.csv.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile, urllib.error.URLError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
