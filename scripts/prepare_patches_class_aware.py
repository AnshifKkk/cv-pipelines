"""
Prepare patches_class_aware dataset for training.

The source folder has images and labels in the same directory (flat layout).
This script:
  - Infers number of classes from all label files (first column = class_id).
  - Creates data/patches_class_aware/train and data/patches_class_aware/val with
    images/ and labels/ subfolders.
  - Splits image+label pairs into train (default 80%) and val (20%) by filename.
  - Prints num_classes and names for use in config.

Usage:
  python scripts/prepare_patches_class_aware.py [--source path] [--val-ratio 0.2]
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


# Default: repo root folder containing both .jpg and .txt
DEFAULT_SOURCE = "patches_class_aware"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
VAL_RATIO = 0.2
SEED = 42


def infer_classes(labels_dir: Path) -> set[int]:
    classes = set()
    for f in labels_dir.glob("*.txt"):
        for line in f.read_text(encoding="utf-8", errors="ignore").strip().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if parts:
                classes.add(int(parts[0]))
    return classes


def find_pairs(source: Path) -> list[tuple[Path, Path]]:
    """Return list of (image_path, label_path) with matching basenames."""
    pairs = []
    for img_path in source.iterdir():
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        stem = img_path.stem
        label_path = source / f"{stem}.txt"
        if label_path.exists():
            pairs.append((img_path, label_path))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare patches_class_aware for train/val.")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(DEFAULT_SOURCE),
        help="Folder containing both images and .txt labels (flat)",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/patches_class_aware"),
        help="Output root: output_root/train/images, output_root/val/labels, etc.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=VAL_RATIO,
        help="Fraction of pairs to use for validation (0–1)",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed for split")
    args = parser.parse_args()

    source = args.source.resolve()
    if not source.is_dir():
        raise SystemExit(f"Source directory not found: {source}")

    pairs = find_pairs(source)
    if not pairs:
        raise SystemExit(f"No image+label pairs found in {source}")

    # Infer number of classes from all label files
    all_classes = infer_classes(source)
    num_classes = len(all_classes)
    class_ids = sorted(all_classes)
    if class_ids != list(range(num_classes)):
        # Class IDs are 0..N-1; if not, we still use them
        pass

    # Train/val split
    random.seed(args.seed)
    random.shuffle(pairs)
    n_val = max(1, int(len(pairs) * args.val_ratio))
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]

    out_root = args.output_root.resolve()
    train_images = out_root / "train" / "images"
    train_labels = out_root / "train" / "labels"
    val_images = out_root / "val" / "images"
    val_labels = out_root / "val" / "labels"
    for d in (train_images, train_labels, val_images, val_labels):
        d.mkdir(parents=True, exist_ok=True)

    for img_path, label_path in train_pairs:
        shutil.copy2(img_path, train_images / img_path.name)
        shutil.copy2(label_path, train_labels / label_path.name)
    for img_path, label_path in val_pairs:
        shutil.copy2(img_path, val_images / img_path.name)
        shutil.copy2(label_path, val_labels / label_path.name)

    print(f"Created: {out_root}")
    print(f"  train: {len(train_pairs)} pairs -> train/images, train/labels")
    print(f"  val:   {len(val_pairs)} pairs -> val/images, val/labels")
    print(f"  num_classes: {num_classes}")
    print(f"  class_ids: {class_ids}")
    print()
    print("Use in config (dataset section):")
    print(f"  images: {out_root / 'train' / 'images'}")
    print(f"  labels: {out_root / 'train' / 'labels'}")
    print(f"  num_classes: {num_classes}")
    print("  names:")
    for i in range(num_classes):
        print(f"    {i}: class_{i}")


if __name__ == "__main__":
    main()
