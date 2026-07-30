#!/usr/bin/env python
"""Fine-tune SAM3 with LoRA adapters on radargram hyperbola masks."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sam3_hyperbola.config import load_config, save_config
from sam3_hyperbola.data import HyperbolaSAM3Dataset, collate_sam3
from sam3_hyperbola.engine import evaluate_model, train_one_epoch
from sam3_hyperbola.modeling import build_sam3_lora_for_training, save_adapter_and_processor
from sam3_hyperbola.utils import resolve_device, seed_everything, seed_worker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from output_dir/latest_adapter and output_dir/trainer_state.pt if present.",
    )
    return parser.parse_args()


def _save_trainer_state(
    path: Path,
    epoch: int,
    optimizer: torch.optim.Optimizer,
    scheduler,
    best_metric: float,
    epochs_without_improvement: int,
    history: list[dict],
) -> None:
    """Persist optimizer/scheduler state so training can resume exactly."""
    torch.save(
        {
            "epoch": epoch,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "best_metric": best_metric,
            "epochs_without_improvement": epochs_without_improvement,
            "history": history,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = resolve_device(config.training.device)
    generator = seed_everything(config.seed)

    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, output_dir / "config_used.yaml")

    # The dataset returns PIL images and masks in original coordinates.  SAM3's
    # processor handles image normalization internally.
    train_dataset = HyperbolaSAM3Dataset(
        processed_root=config.data.processed_root,
        splits_dir=config.data.splits_dir,
        split=config.data.train_split,
        image_mode=config.data.image_mode,
        augmentation=config.augmentation,
        max_instances=config.data.max_instances,
    )
    val_dataset = HyperbolaSAM3Dataset(
        processed_root=config.data.processed_root,
        splits_dir=config.data.splits_dir,
        split=config.data.val_split,
        image_mode=config.data.image_mode,
        augmentation=None,
        max_instances=config.data.max_instances,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        collate_fn=collate_sam3,
        generator=generator,
        worker_init_fn=seed_worker,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(config.training.num_workers > 0),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_sam3,
    )

    print(f"Device: {device}")
    print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")

    latest_dir = output_dir / "latest_adapter"
    trainer_state_path = output_dir / "trainer_state.pt"
    resume_adapter = latest_dir if args.resume and latest_dir.is_dir() else None
    if args.resume and resume_adapter is None:
        print("Resume requested, but latest_adapter was not found. Starting from a fresh adapter.")

    processor, model = build_sam3_lora_for_training(
        config.model,
        device=device,
        resume_adapter_dir=resume_adapter,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.training.lr,
        weight_decay=config.training.weight_decay,
    )

    updates_per_epoch = math.ceil(len(train_loader) / max(1, config.training.grad_accum))
    total_optimizer_steps = max(1, updates_per_epoch * config.training.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_optimizer_steps,
        eta_min=config.training.lr * config.training.min_lr_factor,
    )

    start_epoch = 0
    best_metric = -1.0
    epochs_without_improvement = 0
    history: list[dict] = []

    # Important: the adapter is loaded before optimizer state.  Otherwise the
    # optimizer state would correspond to different trainable parameter tensors.
    if args.resume and trainer_state_path.is_file():
        print(f"Resuming trainer state: {trainer_state_path}")
        state = torch.load(trainer_state_path, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        if state.get("scheduler") is not None:
            scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        best_metric = float(state.get("best_metric", -1.0))
        epochs_without_improvement = int(state.get("epochs_without_improvement", 0))
        history = list(state.get("history", []))

    for epoch in range(start_epoch, config.training.epochs):
        train_metrics = train_one_epoch(
            model=model,
            processor=processor,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            device=device,
            epoch=epoch,
        )
        val_metrics = evaluate_model(
            model=model,
            processor=processor,
            loader=val_loader,
            config=config,
            device=device,
            split_name="val",
        )

        row = {"epoch": epoch, **train_metrics, **val_metrics, "lr": scheduler.get_last_lr()[0]}
        history.append(row)
        (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        metric = float(val_metrics.get("val_semantic_iou", 0.0))
        print(json.dumps(row, indent=2))

        improved = metric > best_metric
        if improved:
            best_metric = metric
            epochs_without_improvement = 0
            best_dir = output_dir / "best_adapter"
            if best_dir.exists():
                shutil.rmtree(best_dir)
            save_adapter_and_processor(model, processor, best_dir)
            (output_dir / "best_metrics.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
            print(f"New best val_semantic_iou={best_metric:.4f}. Saved {best_dir}")
        else:
            epochs_without_improvement += 1

        if config.training.save_latest:
            if latest_dir.exists():
                shutil.rmtree(latest_dir)
            save_adapter_and_processor(model, processor, latest_dir)
            _save_trainer_state(
                trainer_state_path,
                epoch=epoch,
                optimizer=optimizer,
                scheduler=scheduler,
                best_metric=best_metric,
                epochs_without_improvement=epochs_without_improvement,
                history=history,
            )

        if epochs_without_improvement >= config.training.early_stopping_patience:
            print(
                f"Early stopping: no val_semantic_iou improvement for "
                f"{config.training.early_stopping_patience} epochs."
            )
            break

    print(f"Done. Best val_semantic_iou={best_metric:.4f}")


if __name__ == "__main__":
    main()
