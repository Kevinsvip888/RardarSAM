#!/usr/bin/env python
"""Predict masks with a saved SAM3-LoRA adapter."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sam3_hyperbola.config import load_config
from sam3_hyperbola.data import HyperbolaSAM3Dataset
from sam3_hyperbola.engine import predict_semantic_probabilities
from sam3_hyperbola.io import save_prediction_bundle
from sam3_hyperbola.modeling import load_sam3_lora_for_inference
from sam3_hyperbola.postprocess import clean_semantic_mask, probability_to_binary_mask, semantic_to_instances
from sam3_hyperbola.utils import resolve_device, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/predictions/sam3_lora_hyperbola"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.adapter.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {args.adapter}")

    config = load_config(args.config)
    seed_everything(config.seed)
    device = resolve_device(config.training.device)
    processor, model = load_sam3_lora_for_inference(config.model, args.adapter, device=device)

    dataset = HyperbolaSAM3Dataset(
        processed_root=config.data.processed_root,
        splits_dir=config.data.splits_dir,
        split=args.split,
        image_mode=config.data.image_mode,
        augmentation=None,
        max_instances=config.data.max_instances,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: list[dict] = []
    for sample in tqdm(dataset, desc=f"predict {args.split}"):
        image = sample["image"]
        image_id = sample["image_id"]
        prob = predict_semantic_probabilities(
            model=model,
            processor=processor,
            image=image,
            prompt=config.model.prompt,
            device=device,
            precision=config.training.precision,
        )
        mask = probability_to_binary_mask(prob, threshold=config.postprocess.threshold)
        mask = clean_semantic_mask(
            mask,
            min_component_area=config.postprocess.min_component_area,
            closing_kernel=config.postprocess.closing_kernel,
        )
        instances = semantic_to_instances(mask, min_component_area=config.postprocess.min_component_area)
        save_prediction_bundle(
            image=image,
            semantic_mask=mask,
            instance_masks=instances,
            output_dir=args.output_dir,
            image_id=image_id,
            metadata={"prompt": config.model.prompt, "adapter": str(args.adapter)},
        )
        summary.append({"image_id": image_id, "num_instances": len(instances)})

    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved predictions to: {args.output_dir}")


if __name__ == "__main__":
    main()
