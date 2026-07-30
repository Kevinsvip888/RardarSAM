#!/usr/bin/env python
"""Evaluate a saved SAM3-LoRA adapter on one split."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sam3_hyperbola.config import load_config
from sam3_hyperbola.data import HyperbolaSAM3Dataset, collate_sam3
from sam3_hyperbola.engine import evaluate_model
from sam3_hyperbola.modeling import load_sam3_lora_for_inference
from sam3_hyperbola.utils import resolve_device, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output", type=Path, default=None, help="Metrics JSON path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.adapter.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {args.adapter}")

    config = load_config(args.config)
    seed_everything(config.seed)
    device = resolve_device(config.training.device)

    dataset = HyperbolaSAM3Dataset(
        processed_root=config.data.processed_root,
        splits_dir=config.data.splits_dir,
        split=args.split,
        image_mode=config.data.image_mode,
        augmentation=None,
        max_instances=config.data.max_instances,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_sam3)
    processor, model = load_sam3_lora_for_inference(config.model, args.adapter, device=device)
    metrics = evaluate_model(model, processor, loader, config, device=device, split_name=args.split)
    print(json.dumps(metrics, indent=2))

    output = args.output
    if output is None:
        output = Path(config.training.output_dir) / f"metrics_{args.split}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved metrics to: {output}")


if __name__ == "__main__":
    main()
