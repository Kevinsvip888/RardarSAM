"""Losses for SAM3 hyperbola fine-tuning.

The semantic head is the primary training target: it learns a binary mask for the
fixed text prompt, e.g. ``radar hyperbola``.  When the installed SAM3 model also
returns instance proposal tensors, this file adds optional multi-instance mask,
classification, and presence losses.  The instance path is written defensively:
if those tensors are absent or have an unexpected shape, training continues with
semantic supervision only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment

from sam3_hyperbola.config import LossConfig


@dataclass
class LossBreakdown:
    """Container for total loss and named components."""

    total: torch.Tensor
    semantic: torch.Tensor
    instance: torch.Tensor
    cls: torch.Tensor
    presence: torch.Tensor

    def detached(self) -> dict[str, float]:
        """Return Python floats for logging."""
        return {
            "total": float(self.total.detach().cpu()),
            "semantic": float(self.semantic.detach().cpu()),
            "instance": float(self.instance.detach().cpu()),
            "cls": float(self.cls.detach().cpu()),
            "presence": float(self.presence.detach().cpu()),
        }


def sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Binary focal loss on logits.

    Focal loss is useful here because hyperbola pixels are often a small fraction
    of the full radargram image.
    """
    targets = targets.float()
    prob = torch.sigmoid(logits)
    ce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_t * (1.0 - p_t).pow(gamma) * ce_loss
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"Unsupported reduction: {reduction}")


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Soft Dice loss, using logits for numerical stability upstream."""
    probs = torch.sigmoid(logits)
    targets = targets.float()
    intersection = (probs * targets).sum()
    denominator = probs.sum() + targets.sum()
    return 1.0 - (2.0 * intersection + smooth) / (denominator + smooth)


def compute_signed_distance_map(mask: torch.Tensor) -> torch.Tensor:
    """Compute a normalized signed distance map for surface loss.

    Negative values are inside the target mask and positive values are outside.
    The output lives on CPU; callers move it to the prediction device.
    """
    mask_np = mask.detach().cpu().numpy() > 0.5
    if mask_np.all() or (~mask_np).all():
        return torch.zeros_like(mask, dtype=torch.float32)
    dist_outside = distance_transform_edt(~mask_np)
    dist_inside = distance_transform_edt(mask_np)
    signed = dist_outside - dist_inside
    signed = signed / max(float(np.abs(signed).max()), 1e-6)
    return torch.from_numpy(signed.astype(np.float32))


def surface_loss(logits: torch.Tensor, signed_distance: torch.Tensor) -> torch.Tensor:
    """A simple boundary-aware loss term.

    Multiplying predicted foreground probability by the signed distance penalizes
    foreground far outside the object and mildly rewards foreground inside it.
    """
    return (torch.sigmoid(logits) * signed_distance.to(logits.device)).mean()


def resize_logits_to_target(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Resize a 2D logit map to a target mask's spatial shape."""
    if logits.shape[-2:] == target.shape[-2:]:
        return logits
    return F.interpolate(
        logits.unsqueeze(0).unsqueeze(0),
        size=target.shape[-2:],
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)


def normalize_semantic_logits(outputs) -> torch.Tensor:
    """Extract SAM3 semantic logits as a tensor with shape [B, H, W]."""
    semantic = getattr(outputs, "semantic_seg", None)
    if semantic is None:
        raise AttributeError(
            "SAM3 outputs do not contain semantic_seg. Check that your transformers "
            "version supports SAM3 semantic segmentation."
        )
    semantic = semantic.float()
    if semantic.ndim == 4 and semantic.shape[1] == 1:
        semantic = semantic[:, 0]
    if semantic.ndim != 3:
        raise ValueError(f"Expected semantic logits shape [B,H,W], got {tuple(semantic.shape)}")
    return semantic


def normalize_instance_outputs(outputs) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Extract optional SAM3 instance-head tensors.

    Returns ``(None, None, None)`` when tensors are absent or shaped in a way this
    trainer cannot safely interpret.  This keeps the semantic fine-tune usable
    across minor SAM3/Transformers API differences.
    """
    masks = getattr(outputs, "pred_masks", None)
    logits = getattr(outputs, "pred_logits", None)
    presence = getattr(outputs, "presence_logits", None)

    if masks is not None:
        masks = masks.float()
        # Common SAM-style shape: [B, N, 1, H, W].
        if masks.ndim == 5 and masks.shape[2] == 1:
            masks = masks.squeeze(2)
        if masks.ndim != 4:
            return None, None, None

    if logits is not None:
        logits = logits.float()
        if logits.ndim == 3 and logits.shape[-1] == 1:
            logits = logits.squeeze(-1)
        if logits.ndim == 1:
            logits = logits.unsqueeze(0)
        # Expected after normalization: [B, N].
        if logits.ndim != 2:
            return masks, None, presence

    if presence is not None:
        presence = presence.float()

    return masks, logits, presence


def semantic_loss_for_one(
    pred_logits: torch.Tensor,
    gt_mask: torch.Tensor,
    cfg: LossConfig,
    epoch: int,
) -> torch.Tensor:
    """Semantic focal + Dice + ramped surface loss for one image."""
    gt_mask = gt_mask.to(pred_logits.device).float()
    pred_logits = resize_logits_to_target(pred_logits, gt_mask)
    loss = cfg.semantic_focal_weight * sigmoid_focal_loss(
        pred_logits,
        gt_mask,
        alpha=cfg.focal_alpha_semantic,
        gamma=cfg.focal_gamma_semantic,
    )
    loss = loss + cfg.semantic_dice_weight * dice_loss(pred_logits, gt_mask)
    if cfg.semantic_surface_weight > 0:
        ramp = min(1.0, float(epoch) / max(1, cfg.surface_ramp_epochs))
        if ramp > 0:
            distance = compute_signed_distance_map(gt_mask).to(pred_logits.device)
            loss = loss + ramp * cfg.semantic_surface_weight * surface_loss(pred_logits, distance)
    return loss


def _downsample_masks(masks: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    """Resize masks to the native resolution of SAM3 proposal masks."""
    if masks.numel() == 0:
        return masks
    return F.interpolate(
        masks.unsqueeze(1).float(),
        size=target_hw,
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)


def _pairwise_soft_iou(pred_logits: torch.Tensor, gt_masks_small: torch.Tensor) -> torch.Tensor:
    """Pairwise soft IoU between proposal logits and downsampled GT masks."""
    probs = torch.sigmoid(pred_logits)
    pred_flat = probs.flatten(1)
    gt_flat = gt_masks_small.flatten(1)
    intersection = pred_flat @ gt_flat.t()
    pred_sum = pred_flat.sum(dim=1, keepdim=True)
    gt_sum = gt_flat.sum(dim=1).unsqueeze(0)
    union = pred_sum + gt_sum - intersection
    return intersection / (union + 1e-6)


def _presence_target(gt_instance_masks: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    """Return 1 if the image contains at least one non-empty instance mask."""
    present = any(int(mask.sum().item()) > 0 for mask in gt_instance_masks)
    return torch.tensor([1.0 if present else 0.0], device=device)


def instance_loss_for_one(
    pred_masks: torch.Tensor | None,
    pred_logits: torch.Tensor | None,
    presence_logits: torch.Tensor | None,
    gt_instance_masks: list[torch.Tensor],
    cfg: LossConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Optional SAM3 instance-head supervision for one image.

    The code supports multiple hyperbola masks per image.  It uses Hungarian
    matching between SAM3 proposal slots and ground-truth instance masks, then
    applies mask losses to matched slots and focal classification loss to all
    slots.  The semantic loss remains the primary training signal.
    """
    device = None
    if pred_masks is not None:
        device = pred_masks.device
    elif pred_logits is not None:
        device = pred_logits.device
    elif presence_logits is not None:
        device = presence_logits.device
    else:
        return torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0.0)

    zero = torch.tensor(0.0, device=device)

    # Some SAM3 builds may expose only the presence head or may change proposal
    # tensor names.  In that case train the presence signal, skip proposal loss.
    if pred_masks is None or pred_logits is None:
        presence_loss = zero
        if presence_logits is not None:
            presence_loss = cfg.instance_presence_weight * F.binary_cross_entropy_with_logits(
                presence_logits.reshape(-1)[:1], _presence_target(gt_instance_masks, device)
            )
        return zero, zero, presence_loss

    if pred_masks.ndim != 3:
        raise ValueError(f"Expected pred_masks for one image [N,H,W], got {tuple(pred_masks.shape)}")

    num_slots, pred_h, pred_w = pred_masks.shape
    cls_logits = pred_logits.reshape(-1)[:num_slots]

    valid_gt = [mask.float() for mask in gt_instance_masks if int(mask.sum().item()) > 0]
    if not valid_gt:
        # Negative images teach proposal slots to stay inactive.
        cls_target = torch.zeros_like(cls_logits)
        cls_loss = cfg.instance_cls_weight * sigmoid_focal_loss(
            cls_logits,
            cls_target,
            alpha=cfg.focal_alpha_instance,
            gamma=cfg.focal_gamma_instance,
        )
        presence_loss = zero
        if presence_logits is not None:
            presence_loss = cfg.instance_presence_weight * F.binary_cross_entropy_with_logits(
                presence_logits.reshape(-1)[:1], torch.zeros(1, device=device)
            )
        return zero, cls_loss, presence_loss

    gt_stack = torch.stack([mask.to(device) for mask in valid_gt], dim=0)
    gt_small = _downsample_masks(gt_stack, (pred_h, pred_w))
    iou_matrix = _pairwise_soft_iou(pred_masks, gt_small)

    # Matching runs on CPU NumPy because scipy's Hungarian implementation expects
    # arrays.  The matrix is detached: it chooses assignments but does not carry
    # gradients itself.
    cost = -iou_matrix.detach().cpu().numpy()
    cls_bonus = torch.sigmoid(cls_logits).detach().cpu().numpy()[:, None]
    cost = cost - 0.05 * cls_bonus

    row_ind, col_ind = linear_sum_assignment(cost)
    if len(row_ind) == 0:
        return zero, zero, zero

    matched_mask_losses: list[torch.Tensor] = []
    cls_target = torch.zeros_like(cls_logits)

    for slot_idx, gt_idx in zip(row_ind.tolist(), col_ind.tolist()):
        gt = gt_stack[gt_idx]
        pred_up = resize_logits_to_target(pred_masks[slot_idx], gt)
        mask_loss = cfg.instance_focal_weight * sigmoid_focal_loss(
            pred_up,
            gt,
            alpha=cfg.focal_alpha_instance,
            gamma=cfg.focal_gamma_instance,
        )
        mask_loss = mask_loss + cfg.instance_dice_weight * dice_loss(pred_up, gt)
        matched_mask_losses.append(mask_loss)

        # Soft target: high-quality matches should have higher class confidence,
        # but mediocre matches should not be forced to logit infinity.
        cls_target[slot_idx] = iou_matrix[slot_idx, gt_idx].detach().clamp(min=0.01, max=1.0)

    instance_mask_loss = torch.stack(matched_mask_losses).mean() if matched_mask_losses else zero
    cls_loss = cfg.instance_cls_weight * sigmoid_focal_loss(
        cls_logits,
        cls_target,
        alpha=cfg.focal_alpha_instance,
        gamma=cfg.focal_gamma_instance,
    )

    presence_loss = zero
    if presence_logits is not None:
        presence_loss = cfg.instance_presence_weight * F.binary_cross_entropy_with_logits(
            presence_logits.reshape(-1)[:1], torch.ones(1, device=device)
        )

    return instance_mask_loss, cls_loss, presence_loss


def compute_batch_loss(outputs, batch: list[dict], cfg: LossConfig, epoch: int) -> LossBreakdown:
    """Compute all loss terms for one variable-size SAM3 batch."""
    semantic_logits = normalize_semantic_logits(outputs)
    pred_masks, pred_logits, presence_logits = normalize_instance_outputs(outputs)

    sem_losses: list[torch.Tensor] = []
    inst_losses: list[torch.Tensor] = []
    cls_losses: list[torch.Tensor] = []
    presence_losses: list[torch.Tensor] = []

    for b, sample in enumerate(batch):
        sem_losses.append(semantic_loss_for_one(semantic_logits[b], sample["semantic_mask"], cfg, epoch))

        if pred_masks is not None:
            instance_mask_logits = pred_masks[b]
            instance_cls_logits = pred_logits[b] if pred_logits is not None else None
            if presence_logits is not None and presence_logits.ndim > 0:
                # Supports [B], [B,1], or similar batch-first presence tensors.
                instance_presence_logits = presence_logits[b]
            else:
                instance_presence_logits = presence_logits
            inst_loss, cls_loss, presence_loss = instance_loss_for_one(
                instance_mask_logits,
                instance_cls_logits,
                instance_presence_logits,
                sample["instance_masks"],
                cfg,
            )
        else:
            device = semantic_logits.device
            inst_loss = torch.tensor(0.0, device=device)
            cls_loss = torch.tensor(0.0, device=device)
            presence_loss = torch.tensor(0.0, device=device)

        inst_losses.append(inst_loss)
        cls_losses.append(cls_loss)
        presence_losses.append(presence_loss)

    semantic = torch.stack(sem_losses).mean()
    instance = torch.stack(inst_losses).mean()
    cls = torch.stack(cls_losses).mean()
    presence = torch.stack(presence_losses).mean()
    total = semantic + instance + cls + presence
    return LossBreakdown(total=total, semantic=semantic, instance=instance, cls=cls, presence=presence)
