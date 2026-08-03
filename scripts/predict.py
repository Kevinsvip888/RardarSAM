#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from radarseg_sam3.io_utils import atomic_write_json
from radarseg_sam3.metrics import mask_nms
from radarseg_sam3.modeling import build_hyperbola_sam3_image_model
from radarseg_sam3.processor import HyperbolaSam3Processor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict and export SAM 3 hyperbola instances")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bpe-path", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--prompt", default="hyperbola")
    parser.add_argument("--score-threshold", type=float, default=0.3)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--mask-nms-iou", type=float, default=0.8)
    parser.add_argument("--min-area", type=int, default=8)
    parser.add_argument("--max-detections", type=int, default=100)
    parser.add_argument("--use-presence", action="store_true")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(path)


def save_coordinates(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ys, xs = np.where(mask)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["x", "y"])
        writer.writerows(zip(xs.tolist(), ys.tolist()))


def overlay_masks(image: Image.Image, masks: np.ndarray) -> Image.Image:
    base = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    palette = np.asarray(
        [[255, 99, 71], [30, 144, 255], [50, 205, 50], [255, 215, 0], [186, 85, 211]],
        dtype=np.float32,
    )
    for index, mask in enumerate(masks):
        color = palette[index % len(palette)]
        base[mask] = 0.55 * base[mask] + 0.45 * color
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")


def main() -> None:
    args = parse_args()
    for threshold in (args.score_threshold, args.mask_threshold):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("score and mask thresholds must be in [0, 1]")
    if not args.checkpoint.is_file() or not args.bpe_path.is_file():
        raise FileNotFoundError("Checkpoint or BPE vocabulary is missing")
    image_paths = sorted(
        path for path in args.input_root.rglob("*") if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    )
    if not image_paths:
        raise RuntimeError(f"No images found under {args.input_root}")

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    model = build_hyperbola_sam3_image_model(
        bpe_path=str(args.bpe_path),
        device=args.device,
        eval_mode=True,
        checkpoint_path=str(args.checkpoint),
        load_from_HF=False,
        freeze_patterns=(),
    )
    processor = HyperbolaSam3Processor(model, device=args.device, use_presence=args.use_presence)

    for image_path in tqdm(image_paths, desc="Predicting"):
        image = Image.open(image_path).convert("RGB")
        state = processor.set_image(image)
        raw = processor.predict_raw(
            prompt=args.prompt,
            state=state,
            minimum_score=args.score_threshold,
            max_detections=args.max_detections,
        )
        scores = raw["scores"].detach().float().cpu().numpy()
        boxes = raw["boxes"].detach().float().cpu().numpy()
        masks = raw["mask_probabilities"].detach().float().cpu().numpy() >= args.mask_threshold
        valid = masks.reshape(masks.shape[0], -1).sum(axis=1) >= args.min_area
        masks, scores, boxes = masks[valid], scores[valid], boxes[valid]
        kept = mask_nms(masks, scores, args.mask_nms_iou)
        masks, scores, boxes = masks[kept], scores[kept], boxes[kept]

        relative_stem = image_path.relative_to(args.input_root).with_suffix("")
        sample_root = args.output_root / relative_stem
        objects_root = sample_root / "objects"
        coordinates_root = sample_root / "coordinates"
        union = np.any(masks, axis=0) if masks.shape[0] else np.zeros((image.height, image.width), dtype=bool)
        save_mask(union, sample_root / "mask_all_pred.png")
        overlay_masks(image, masks).save(sample_root / "overlay.png")
        instances = []
        for index, (mask, score, box) in enumerate(zip(masks, scores, boxes), start=1):
            mask_name = f"object_{index:03d}_pred.png"
            csv_name = f"object_{index:03d}_pixels.csv"
            save_mask(mask, objects_root / mask_name)
            save_coordinates(mask, coordinates_root / csv_name)
            instances.append(
                {
                    "instance_id": index,
                    "score": float(score),
                    "bbox_xyxy": [float(value) for value in box],
                    "area": int(mask.sum()),
                    "mask_path": f"objects/{mask_name}",
                    "coordinates_path": f"coordinates/{csv_name}",
                }
            )
        atomic_write_json(
            {
                "image": str(image_path),
                "original_image_size": [image.height, image.width],
                "prompt": args.prompt,
                "score_threshold": args.score_threshold,
                "mask_threshold": args.mask_threshold,
                "use_presence": args.use_presence,
                "instances": instances,
            },
            sample_root / "prediction.json",
        )


if __name__ == "__main__":
    main()
