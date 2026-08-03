from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


def mask_iou_matrix(gt_masks: np.ndarray, pred_masks: np.ndarray) -> np.ndarray:
    gt_masks = np.asarray(gt_masks, dtype=bool)
    pred_masks = np.asarray(pred_masks, dtype=bool)
    if gt_masks.ndim != 3 or pred_masks.ndim != 3:
        raise ValueError("gt_masks and pred_masks must have shape [N, H, W]")
    if gt_masks.shape[1:] != pred_masks.shape[1:]:
        raise ValueError(
            f"Mask spatial shapes differ: gt={gt_masks.shape[1:]}, pred={pred_masks.shape[1:]}"
        )
    if gt_masks.shape[0] == 0 or pred_masks.shape[0] == 0:
        return np.zeros((gt_masks.shape[0], pred_masks.shape[0]), dtype=np.float64)
    gt = gt_masks.reshape(gt_masks.shape[0], -1).astype(np.int64)
    pred = pred_masks.reshape(pred_masks.shape[0], -1).astype(np.int64)
    intersections = gt @ pred.T
    gt_area = gt.sum(axis=1, keepdims=True)
    pred_area = pred.sum(axis=1, keepdims=True).T
    unions = gt_area + pred_area - intersections
    return intersections / np.maximum(unions, 1)


def match_instances(
    gt_masks: np.ndarray,
    pred_masks: np.ndarray,
    iou_threshold: float = 0.5,
) -> tuple[int, int, int, list[float]]:
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in [0, 1]")
    num_gt = int(gt_masks.shape[0])
    num_pred = int(pred_masks.shape[0])
    if num_gt == 0:
        return 0, num_pred, 0, []
    if num_pred == 0:
        return 0, 0, num_gt, []

    ious = mask_iou_matrix(gt_masks, pred_masks)
    gt_indices, pred_indices = linear_sum_assignment(1.0 - ious)
    matched = [
        float(ious[gt_idx, pred_idx])
        for gt_idx, pred_idx in zip(gt_indices, pred_indices)
        if ious[gt_idx, pred_idx] >= iou_threshold
    ]
    true_positives = len(matched)
    return true_positives, num_pred - true_positives, num_gt - true_positives, matched


@dataclass
class InstanceMetricAccumulator:
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    matched_iou_sum: float = 0.0
    matched_count: int = 0
    absolute_count_error: float = 0.0
    images: int = 0

    def update(
        self,
        gt_masks: np.ndarray,
        pred_masks: np.ndarray,
        *,
        iou_threshold: float = 0.5,
    ) -> None:
        tp, fp, fn, matched = match_instances(gt_masks, pred_masks, iou_threshold)
        self.true_positives += tp
        self.false_positives += fp
        self.false_negatives += fn
        self.matched_iou_sum += float(sum(matched))
        self.matched_count += len(matched)
        self.absolute_count_error += abs(int(pred_masks.shape[0]) - int(gt_masks.shape[0]))
        self.images += 1

    def compute(self) -> dict[str, float]:
        precision = self.true_positives / max(self.true_positives + self.false_positives, 1)
        recall = self.true_positives / max(self.true_positives + self.false_negatives, 1)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
        return {
            "instance_precision": float(precision),
            "instance_recall": float(recall),
            "instance_f1": float(f1),
            "mean_matched_iou": self.matched_iou_sum / max(self.matched_count, 1),
            "count_mae": self.absolute_count_error / max(self.images, 1),
            "true_positives": float(self.true_positives),
            "false_positives": float(self.false_positives),
            "false_negatives": float(self.false_negatives),
        }


def mask_nms(masks: np.ndarray, scores: np.ndarray, iou_threshold: float | None) -> np.ndarray:
    """Return kept indices in descending score order using mask IoU NMS."""
    if masks.shape[0] != scores.shape[0]:
        raise ValueError("masks and scores must contain the same number of instances")
    order = np.argsort(-scores)
    if iou_threshold is None:
        return order
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("NMS IoU threshold must be in [0, 1]")
    kept: list[int] = []
    for index in order:
        if not kept:
            kept.append(int(index))
            continue
        candidate = masks[index : index + 1]
        selected = masks[np.asarray(kept)]
        if float(mask_iou_matrix(candidate, selected).max(initial=0.0)) < iou_threshold:
            kept.append(int(index))
    return np.asarray(kept, dtype=np.int64)


@dataclass
class _APImageRecord:
    scores: np.ndarray
    ious: np.ndarray
    num_gt: int


class MaskAveragePrecisionAccumulator:
    """Dataset-level mask AP using globally ranked predictions.

    Only score vectors and prediction-to-GT IoU matrices are retained, so a
    threshold sweep does not store duplicate full-resolution masks.
    """

    def __init__(self) -> None:
        self._records: list[_APImageRecord] = []

    def update(
        self,
        gt_masks: np.ndarray,
        pred_masks: np.ndarray,
        pred_scores: np.ndarray,
    ) -> None:
        pred_scores = np.asarray(pred_scores, dtype=np.float64)
        if pred_masks.shape[0] != pred_scores.shape[0]:
            raise ValueError("pred_masks and pred_scores must have equal length")
        ious = mask_iou_matrix(gt_masks, pred_masks).T  # [num_pred, num_gt]
        self._records.append(
            _APImageRecord(
                scores=pred_scores.copy(),
                ious=ious,
                num_gt=int(gt_masks.shape[0]),
            )
        )

    @staticmethod
    def _interpolated_ap(precision: np.ndarray, recall: np.ndarray) -> float:
        recall_points = np.linspace(0.0, 1.0, 101)
        values = []
        for recall_level in recall_points:
            eligible = precision[recall >= recall_level]
            values.append(float(eligible.max()) if eligible.size else 0.0)
        return float(np.mean(values))

    def _evaluate_iou(self, threshold: float) -> tuple[float, float]:
        total_gt = sum(record.num_gt for record in self._records)
        ranked: list[tuple[float, int, int]] = []
        for image_index, record in enumerate(self._records):
            ranked.extend(
                (float(score), image_index, pred_index)
                for pred_index, score in enumerate(record.scores)
            )
        ranked.sort(key=lambda item: item[0], reverse=True)
        if not ranked:
            return 0.0, 0.0

        matched = [np.zeros(record.num_gt, dtype=bool) for record in self._records]
        tp = np.zeros(len(ranked), dtype=np.float64)
        fp = np.zeros(len(ranked), dtype=np.float64)
        for rank, (_, image_index, pred_index) in enumerate(ranked):
            record = self._records[image_index]
            if record.num_gt == 0:
                fp[rank] = 1.0
                continue
            available = ~matched[image_index]
            if not np.any(available):
                fp[rank] = 1.0
                continue
            ious = record.ious[pred_index].copy()
            ious[~available] = -1.0
            gt_index = int(np.argmax(ious))
            if float(ious[gt_index]) >= threshold:
                matched[image_index][gt_index] = True
                tp[rank] = 1.0
            else:
                fp[rank] = 1.0

        cumulative_tp = np.cumsum(tp)
        cumulative_fp = np.cumsum(fp)
        precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1.0)
        recall = cumulative_tp / max(total_gt, 1)
        return self._interpolated_ap(precision, recall), float(recall[-1])

    def compute(self) -> dict[str, float]:
        thresholds = np.arange(0.50, 0.96, 0.05)
        values = {round(float(threshold), 2): self._evaluate_iou(float(threshold)) for threshold in thresholds}
        aps = [item[0] for item in values.values()]
        recalls = [item[1] for item in values.values()]
        return {
            "mask_ap": float(np.mean(aps)) if aps else 0.0,
            "mask_ap50": float(values[0.5][0]),
            "mask_ap75": float(values[0.75][0]),
            "mask_ar": float(np.mean(recalls)) if recalls else 0.0,
        }
