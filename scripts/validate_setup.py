#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from radarseg_sam3.processed_dataset import load_instance_mask_stack, load_processed_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the existing processed radargram dataset for native SAM 3 training"
    )
    parser.add_argument("--processed-root", type=Path, default=Path("dataset/processed"))
    parser.add_argument("--splits-dir", type=Path, default=Path("dataset/splits"))
    parser.add_argument("--min-area", type=int, default=4)
    parser.add_argument("--limit-per-split", type=int, default=None)
    parser.add_argument("--require-sam3", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.min_area <= 0:
        raise ValueError("min-area must be positive")

    errors: list[str] = []
    summaries: list[str] = []
    for split in ("train", "val", "test"):
        try:
            records = load_processed_records(
                args.processed_root,
                args.splits_dir,
                split,
                limit=args.limit_per_split,
                seed=42,
            )
        except Exception as exc:  # collect all split failures in one report
            errors.append(f"{split}: {exc}")
            continue

        total_instances = 0
        for record in records:
            try:
                if not record.image_path.is_file():
                    raise FileNotFoundError(record.image_path)
                with Image.open(record.image_path) as image:
                    if image.size != (record.width, record.height):
                        raise ValueError(
                            f"image size={image.size}, manifest={(record.width, record.height)}"
                        )
                masks = load_instance_mask_stack(
                    record,
                    min_area=args.min_area,
                    strict_count=True,
                )
                if masks.shape[0] == 0:
                    raise ValueError("no valid object masks after min-area filtering")
                total_instances += int(masks.shape[0])
            except Exception as exc:
                errors.append(f"{split}/{record.image_id}: {exc}")
                if len(errors) >= 50:
                    break
        summaries.append(
            f"{split}: {len(records)} images, {total_instances} valid instances"
        )

    if args.require_sam3:
        try:
            import sam3  # noqa: F401
        except ImportError:
            errors.append("Official SAM 3 package is not importable")

    if errors:
        raise RuntimeError("Setup validation failed:\n- " + "\n- ".join(errors[:50]))
    print("Processed dataset is valid for direct SAM 3 instance fine-tuning")
    for summary in summaries:
        print(summary)


if __name__ == "__main__":
    main()
