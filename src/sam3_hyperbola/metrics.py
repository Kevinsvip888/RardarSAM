"""Semantic and instance-level metrics for binary hyperbola masks."""
from __future__ import annotations

import numpy as np
import torch


def binary_mask_stats(pred: torch.Tensor | np.ndarray, target: torch.Tensor | np.ndarray) -> dict[str, float]:
    """Return IoU, Dice, precision, and recall for one binary mask pair."""
    pred_np = _to_bool(pred)
    target_np = _to_bool(target)
    if pred_np.shape != target_np.shape:
        raise ValueError(f"Shape mismatch: pred={pred_np.shape}, target={target_np.shape}")

    tp = float(np.logical_and(pred_np, target_np).sum())
    fp = float(np.logical_and(pred_np, ~target_np).sum())
    fn = float(np.logical_and(~pred_np, target_np).sum())

    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    iou = tp / (tp + fp + fn + 1e-6)
    dice = 2.0 * tp / (2.0 * tp + fp + fn + 1e-6)
    return {"iou": iou, "dice": dice, "precision": precision, "recall": recall}


def match_instances_at_iou(
    pred_masks: list[np.ndarray],
    gt_masks: list[torch.Tensor | np.ndarray],
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """Greedily match predicted and GT instances by IoU.

    This is a lightweight instance metric suitable for development.  It is not a
    full COCO AP implementation; it reports precision/recall/F1 at one IoU
    threshold and the mean IoU of matched pairs.
    """
    gt_np = [_to_bool(mask) for mask in gt_masks if _to_bool(mask).sum() > 0]
    pred_np = [_to_bool(mask) for mask in pred_masks if _to_bool(mask).sum() > 0]

    if not gt_np and not pred_np:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "mean_matched_iou": 1.0, "tp": 0, "fp": 0, "fn": 0}
    if not pred_np:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "mean_matched_iou": 0.0, "tp": 0, "fp": 0, "fn": len(gt_np)}
    if not gt_np:
        return {"precision": 0.0, "recall": 1.0, "f1": 0.0, "mean_matched_iou": 0.0, "tp": 0, "fp": len(pred_np), "fn": 0}

    pairs: list[tuple[float, int, int]] = []
    for p_idx, pred in enumerate(pred_np):
        for g_idx, gt in enumerate(gt_np):
            pairs.append((_iou_np(pred, gt), p_idx, g_idx))
    pairs.sort(reverse=True, key=lambda item: item[0])

    used_pred: set[int] = set()
    used_gt: set[int] = set()
    matched_ious: list[float] = []
    for iou, p_idx, g_idx in pairs:
        if iou < iou_threshold:
            break
        if p_idx in used_pred or g_idx in used_gt:
            continue
        used_pred.add(p_idx)
        used_gt.add(g_idx)
        matched_ious.append(float(iou))

    tp = len(matched_ious)
    fp = len(pred_np) - tp
    fn = len(gt_np) - tp
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-6)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_matched_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
    }


def aggregate_dicts(rows: list[dict[str, float]]) -> dict[str, float]:
    """Average a list of metric dictionaries key by key."""
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row})
    out: dict[str, float] = {}
    for key in keys:
        values = [float(row[key]) for row in rows if key in row]
        if values:
            out[key] = float(np.mean(values))
    return out


def _to_bool(mask: torch.Tensor | np.ndarray) -> np.ndarray:
    """Convert Tensor/NumPy masks to boolean NumPy arrays."""
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()
    return np.asarray(mask) > 0.5


def _iou_np(a: np.ndarray, b: np.ndarray) -> float:
    """IoU for two boolean arrays."""
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / (union + 1e-6))
