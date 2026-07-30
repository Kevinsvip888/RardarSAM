"""Training, evaluation, and prediction loops for SAM3-LoRA."""
from __future__ import annotations

from collections import defaultdict
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from sam3_hyperbola.config import Config
from sam3_hyperbola.losses import compute_batch_loss, normalize_semantic_logits, resize_logits_to_target
from sam3_hyperbola.metrics import aggregate_dicts, binary_mask_stats, match_instances_at_iou
from sam3_hyperbola.postprocess import clean_semantic_mask, probability_to_binary_mask, semantic_to_instances
from sam3_hyperbola.utils import autocast_context, move_batch_to_device


def make_processor_inputs(processor, batch: list[dict], prompt: str, device: torch.device) -> dict:
    """Convert a list of dataset samples into SAM3 processor tensors.

    The processor handles image resizing, normalization, and text tokenization.
    Ground-truth masks are not passed to the processor; losses resize SAM3 logits
    back to each original mask shape.
    """
    images = [sample["image"] for sample in batch]
    text = [prompt for _ in batch]
    inputs = processor(images=images, text=text, return_tensors="pt")
    return move_batch_to_device(inputs, device)


@torch.no_grad()
def predict_semantic_probabilities(
    model,
    processor,
    image: Image.Image,
    prompt: str,
    device: torch.device,
    precision: str = "auto",
) -> np.ndarray:
    """Return a full-resolution hyperbola probability map for one PIL image."""
    inputs = processor(images=image, text=prompt, return_tensors="pt")
    inputs = move_batch_to_device(inputs, device)
    with autocast_context(device, precision):
        outputs = model(**inputs)
    sem_logits = normalize_semantic_logits(outputs)[0]

    # Resize raw logits to the original radargram size before applying sigmoid.
    # This keeps output masks in the dataset's pixel coordinate system.
    target = torch.zeros((image.height, image.width), device=sem_logits.device)
    sem_logits = resize_logits_to_target(sem_logits.float(), target)
    return torch.sigmoid(sem_logits).detach().cpu().numpy()


def train_one_epoch(
    model,
    processor,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    config: Config,
    device: torch.device,
    epoch: int,
) -> dict[str, float]:
    """Run one training epoch and return averaged loss components."""
    model.train()
    running: dict[str, list[float]] = defaultdict(list)
    optimizer.zero_grad(set_to_none=True)

    grad_accum = max(1, int(config.training.grad_accum))
    progress = tqdm(loader, desc=f"train epoch {epoch + 1}/{config.training.epochs}")
    for step, batch in enumerate(progress):
        inputs = make_processor_inputs(processor, batch, config.model.prompt, device)
        with autocast_context(device, config.training.precision):
            outputs = model(**inputs)
            loss_breakdown = compute_batch_loss(outputs, batch, config.loss, epoch=epoch)
            loss = loss_breakdown.total / grad_accum

        loss.backward()

        is_update_step = (step + 1) % grad_accum == 0 or (step + 1) == len(loader)
        if is_update_step:
            if config.training.grad_clip and config.training.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=float(config.training.grad_clip),
                )
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        values = loss_breakdown.detached()
        for key, value in values.items():
            running[key].append(value)
        progress.set_postfix({key: f"{np.mean(vals):.4f}" for key, vals in running.items() if vals})

    return {f"train_{key}": float(np.mean(values)) for key, values in running.items()}


@torch.no_grad()
def evaluate_model(
    model,
    processor,
    loader: DataLoader,
    config: Config,
    device: torch.device,
    split_name: str = "val",
) -> dict[str, float]:
    """Evaluate semantic masks and connected-component instance masks."""
    model.eval()
    semantic_rows: list[dict[str, float]] = []
    instance_rows: list[dict[str, float]] = []
    loss_rows: list[dict[str, float]] = []

    progress = tqdm(loader, desc=f"evaluate {split_name}")
    for batch in progress:
        inputs = make_processor_inputs(processor, batch, config.model.prompt, device)
        with autocast_context(device, config.training.precision):
            outputs = model(**inputs)
            loss_breakdown = compute_batch_loss(outputs, batch, config.loss, epoch=config.training.epochs)
        loss_rows.append(loss_breakdown.detached())

        sem_logits = normalize_semantic_logits(outputs).float()
        for idx, sample in enumerate(batch):
            gt_sem = sample["semantic_mask"]
            pred_logits = resize_logits_to_target(sem_logits[idx], gt_sem.to(device))
            prob = torch.sigmoid(pred_logits).detach().cpu().numpy()
            pred = probability_to_binary_mask(prob, threshold=config.postprocess.threshold)
            pred = clean_semantic_mask(
                pred,
                min_component_area=config.postprocess.min_component_area,
                closing_kernel=config.postprocess.closing_kernel,
            )

            semantic_rows.append(binary_mask_stats(pred, gt_sem))
            instances = semantic_to_instances(
                pred,
                min_component_area=config.postprocess.min_component_area,
            )
            instance_rows.append(match_instances_at_iou(instances, sample["instance_masks"], iou_threshold=0.5))

    semantic = {f"{split_name}_semantic_{k}": v for k, v in aggregate_dicts(semantic_rows).items()}
    instance = {f"{split_name}_instance_{k}": v for k, v in aggregate_dicts(instance_rows).items()}
    losses = {f"{split_name}_loss_{k}": v for k, v in aggregate_dicts(loss_rows).items()}
    return {**semantic, **instance, **losses}
