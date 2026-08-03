#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from radarseg_sam3.io_utils import atomic_write_json
from radarseg_sam3.metrics import (
    InstanceMetricAccumulator,
    MaskAveragePrecisionAccumulator,
    mask_nms,
)
from radarseg_sam3.modeling import build_hyperbola_sam3_image_model
from radarseg_sam3.processed_dataset import load_instance_mask_stack, load_processed_records
from radarseg_sam3.processor import HyperbolaSam3Processor


def float_list(value: str) -> list[float]:
    values = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not values or any(not 0.0 <= item <= 1.0 for item in values):
        raise argparse.ArgumentTypeError("thresholds must be comma-separated values in [0, 1]")
    return sorted(set(values))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SAM 3 directly on the existing processed dataset"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path, default=Path("dataset/processed"))
    parser.add_argument("--splits-dir", type=Path, default=Path("dataset/splits"))
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--bpe-path", type=Path, required=True)
    parser.add_argument("--prompt", default="hyperbola")
    parser.add_argument(
        "--score-thresholds",
        type=float_list,
        default=float_list("0.05,0.1,0.2,0.3,0.4,0.5"),
    )
    parser.add_argument(
        "--mask-thresholds",
        type=float_list,
        default=float_list("0.4,0.5,0.6"),
    )
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--mask-nms-iou", type=float, default=0.8)
    parser.add_argument("--min-pred-area", type=int, default=8)
    parser.add_argument("--min-gt-area", type=int, default=4)
    parser.add_argument("--max-detections", type=int, default=100)
    parser.add_argument("--limit-images", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-presence", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/sam3_instance/evaluation"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not args.bpe_path.is_file():
        raise FileNotFoundError(args.bpe_path)
    if args.min_pred_area <= 0 or args.min_gt_area <= 0 or args.max_detections <= 0:
        raise ValueError("areas and max-detections must be positive")
    if not 0.0 <= args.match_iou <= 1.0:
        raise ValueError("match-iou must be in [0, 1]")

    records = load_processed_records(
        args.processed_root,
        args.splits_dir,
        args.split,
        limit=args.limit_images,
        seed=args.seed,
    )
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
    processor = HyperbolaSam3Processor(
        model,
        device=args.device,
        use_presence=args.use_presence,
    )

    combinations = [
        (score_threshold, mask_threshold)
        for score_threshold in args.score_thresholds
        for mask_threshold in args.mask_thresholds
    ]
    instance_accumulators = {combo: InstanceMetricAccumulator() for combo in combinations}
    ap_accumulators = {combo: MaskAveragePrecisionAccumulator() for combo in combinations}
    minimum_score = min(args.score_thresholds)

    for record in tqdm(records, desc=f"SAM 3 {args.split}"):
        image = Image.open(record.image_path).convert("RGB")
        state = processor.set_image(image)
        raw = processor.predict_raw(
            prompt=args.prompt,
            state=state,
            minimum_score=minimum_score,
            max_detections=args.max_detections,
        )
        scores = raw["scores"].detach().float().cpu().numpy()
        probabilities = raw["mask_probabilities"].detach().float().cpu().numpy()
        gt_masks = load_instance_mask_stack(
            record,
            min_area=args.min_gt_area,
            strict_count=True,
        )

        for mask_threshold in args.mask_thresholds:
            binary = probabilities >= mask_threshold
            if binary.shape[0]:
                valid = binary.reshape(binary.shape[0], -1).sum(axis=1) >= args.min_pred_area
            else:
                valid = np.zeros((0,), dtype=bool)
            candidate_masks = binary[valid]
            candidate_scores = scores[valid]
            kept = mask_nms(candidate_masks, candidate_scores, args.mask_nms_iou)
            candidate_masks = candidate_masks[kept]
            candidate_scores = candidate_scores[kept]

            for score_threshold in args.score_thresholds:
                combo = (score_threshold, mask_threshold)
                selected = candidate_scores >= score_threshold
                pred_masks = candidate_masks[selected]
                pred_scores = candidate_scores[selected]
                instance_accumulators[combo].update(
                    gt_masks,
                    pred_masks,
                    iou_threshold=args.match_iou,
                )
                ap_accumulators[combo].update(gt_masks, pred_masks, pred_scores)

    rows: list[dict[str, float]] = []
    for combo in combinations:
        score_threshold, mask_threshold = combo
        rows.append(
            {
                "score_threshold": score_threshold,
                "mask_threshold": mask_threshold,
                **instance_accumulators[combo].compute(),
                **ap_accumulators[combo].compute(),
            }
        )

    rows.sort(
        key=lambda item: (item["instance_f1"], item["mask_ap50"], item["mask_ap"]),
        reverse=True,
    )
    payload = {
        "checkpoint": str(args.checkpoint.resolve()),
        "processed_root": str(args.processed_root.expanduser().resolve()),
        "splits_dir": str(args.splits_dir.expanduser().resolve()),
        "split": args.split,
        "num_images": len(records),
        "prompt": args.prompt,
        "use_presence": args.use_presence,
        "best": rows[0] if rows else None,
        "results": rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(payload, args.output_dir / "threshold_sweep.json")
    print(json.dumps(payload["best"], indent=2))


if __name__ == "__main__":
    main()
