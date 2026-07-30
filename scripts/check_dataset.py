#!/usr/bin/env python
"""Validate the processed radargram dataset before SAM3 fine-tuning."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sam3_hyperbola.data import load_manifest, read_split_ids, row_to_record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-root", type=Path, default=Path("dataset/processed"))
    parser.add_argument("--splits-dir", type=Path, default=Path("dataset/splits"))
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--max-errors", type=int, default=20)
    parser.add_argument("--check-pixels", action="store_true", help="Open every image/mask and check size/content.")
    return parser.parse_args()


def _image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def _mask_nonzero(path: Path) -> int:
    with Image.open(path) as image:
        return int((np.asarray(image.convert("L")) > 0).sum())


def main() -> None:
    args = parse_args()
    df = load_manifest(args.processed_root)
    errors: list[str] = []

    for _, row in df.iterrows():
        record = row_to_record(row, args.processed_root)
        if not record.image_path.is_file():
            errors.append(f"{record.image_id}: missing image {record.image_path}")
            continue
        if not record.semantic_mask_path.is_file():
            errors.append(f"{record.image_id}: missing semantic mask {record.semantic_mask_path}")
        if not record.instance_mask_dir.is_dir():
            errors.append(f"{record.image_id}: missing instance mask dir {record.instance_mask_dir}")
        else:
            mask_paths = sorted(record.instance_mask_dir.glob("*.png"))
            if not mask_paths:
                errors.append(f"{record.image_id}: no instance masks in {record.instance_mask_dir}")
            if len(mask_paths) != int(record.num_instances):
                errors.append(
                    f"{record.image_id}: manifest num_instances={record.num_instances}, "
                    f"found {len(mask_paths)} PNG masks"
                )

        if args.check_pixels:
            try:
                width, height = _image_size(record.image_path)
                if (width, height) != (record.width, record.height):
                    errors.append(
                        f"{record.image_id}: manifest size {(record.width, record.height)} "
                        f"!= actual image size {(width, height)}"
                    )
                if record.semantic_mask_path.is_file():
                    if _image_size(record.semantic_mask_path) != (width, height):
                        errors.append(
                            f"{record.image_id}: semantic mask size mismatch "
                            f"{record.semantic_mask_path}"
                        )

                for mask_path in sorted(record.instance_mask_dir.glob("*.png")):
                    if _image_size(mask_path) != (width, height):
                        errors.append(f"{record.image_id}: mask size mismatch {mask_path}")
                    if _mask_nonzero(mask_path) == 0:
                        errors.append(f"{record.image_id}: empty instance mask {mask_path}")
            except Exception as exc:
                errors.append(f"{record.image_id}: pixel check failed: {exc}")

        if len(errors) >= args.max_errors:
            break

    manifest_ids = set(df["image_id"].astype(str))
    print(f"Manifest rows: {len(df)}")
    for split in args.splits:
        split_ids = set(read_split_ids(args.splits_dir, split))
        missing = sorted(split_ids - manifest_ids)
        print(f"Split {split}: {len(split_ids)} IDs")
        if missing:
            errors.append(f"split {split}: {len(missing)} IDs not in manifest, first={missing[:5]}")

    if errors:
        print("\nErrors:")
        for error in errors[: args.max_errors]:
            print(f"- {error}")
        raise SystemExit(1)

    print("Dataset check passed.")


if __name__ == "__main__":
    main()
