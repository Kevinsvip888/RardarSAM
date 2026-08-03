from __future__ import annotations

import numpy as np

from radarseg_sam3.metrics import InstanceMetricAccumulator, mask_nms, match_instances


def square(y: int, x: int) -> np.ndarray:
    mask = np.zeros((10, 10), dtype=bool)
    mask[y : y + 3, x : x + 3] = True
    return mask


def test_instance_matching() -> None:
    gt = np.stack([square(1, 1), square(5, 5)])
    pred = np.stack([square(5, 5), square(1, 1), square(0, 7)])
    tp, fp, fn, matched = match_instances(gt, pred, iou_threshold=0.5)
    assert (tp, fp, fn) == (2, 1, 0)
    assert matched == [1.0, 1.0]


def test_accumulator_empty_predictions() -> None:
    gt = np.stack([square(1, 1)])
    pred = np.zeros((0, 10, 10), dtype=bool)
    accumulator = InstanceMetricAccumulator()
    accumulator.update(gt, pred)
    metrics = accumulator.compute()
    assert metrics["instance_recall"] == 0.0
    assert metrics["false_negatives"] == 1.0
    assert metrics["count_mae"] == 1.0


def test_mask_nms() -> None:
    masks = np.stack([square(1, 1), square(1, 1), square(6, 6)])
    scores = np.asarray([0.9, 0.8, 0.7])
    kept = mask_nms(masks, scores, 0.8)
    assert kept.tolist() == [0, 2]


def test_large_mask_iou_does_not_overflow() -> None:
    mask = np.ones((1, 64, 64), dtype=bool)
    from radarseg_sam3.metrics import mask_iou_matrix

    assert mask_iou_matrix(mask, mask)[0, 0] == 1.0


def test_mask_average_precision_perfect_predictions() -> None:
    from radarseg_sam3.metrics import MaskAveragePrecisionAccumulator

    gt = np.zeros((2, 10, 10), dtype=np.uint8)
    gt[0, 1:4, 1:4] = 1
    gt[1, 6:9, 6:9] = 1
    accumulator = MaskAveragePrecisionAccumulator()
    accumulator.update(gt, gt.copy(), np.asarray([0.9, 0.8]))
    metrics = accumulator.compute()
    assert metrics["mask_ap"] == 1.0
    assert metrics["mask_ap50"] == 1.0
    assert metrics["mask_ap75"] == 1.0
