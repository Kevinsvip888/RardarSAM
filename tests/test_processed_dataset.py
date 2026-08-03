from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from radarseg_sam3.processed_dataset import (
    load_instance_mask_stack,
    load_processed_records,
    mask_to_xyxy_exclusive,
    stable_numeric_image_id,
)


def _make_dataset(root: Path) -> tuple[Path, Path]:
    processed = root / "processed"
    splits = root / "splits"
    (processed / "annotations").mkdir(parents=True)
    (processed / "images").mkdir(parents=True)
    (processed / "instance_masks" / "sample_a").mkdir(parents=True)
    splits.mkdir(parents=True)

    image = np.zeros((12, 20, 3), dtype=np.uint8)
    Image.fromarray(image).save(processed / "images" / "sample_a.png")
    mask1 = np.zeros((12, 20), dtype=np.uint8)
    mask1[2:6, 3:8] = 255
    mask2 = np.zeros((12, 20), dtype=np.uint8)
    mask2[5:10, 11:18] = 255
    Image.fromarray(mask1).save(processed / "instance_masks" / "sample_a" / "object_001.png")
    Image.fromarray(mask2).save(processed / "instance_masks" / "sample_a" / "object_002.png")

    pd.DataFrame(
        [
            {
                "image_id": "sample_a",
                "image_path": "images/sample_a.png",
                "instance_mask_dir": "instance_masks/sample_a",
                "width": 20,
                "height": 12,
                "num_instances": 2,
            }
        ]
    ).to_csv(processed / "annotations" / "manifest.csv", index=False)
    for split in ("train", "val", "test"):
        (splits / f"{split}.txt").write_text("sample_a\n", encoding="utf-8")
    return processed, splits


def test_loads_existing_processed_masks_without_export(tmp_path: Path) -> None:
    processed, splits = _make_dataset(tmp_path)
    records = load_processed_records(processed, splits, "train")
    assert len(records) == 1
    masks = load_instance_mask_stack(records[0], min_area=1)
    assert masks.shape == (2, 12, 20)
    assert int(masks[0].sum()) == 20
    assert int(masks[1].sum()) == 35


def test_box_uses_exclusive_maximum_coordinate() -> None:
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:5, 3:7] = 1
    assert mask_to_xyxy_exclusive(mask) == (3.0, 2.0, 7.0, 5.0)


def test_stable_numeric_id_is_deterministic() -> None:
    assert stable_numeric_image_id("sample_a") == stable_numeric_image_id("sample_a")
    assert stable_numeric_image_id("sample_a") != stable_numeric_image_id("sample_b")


def test_dataset_builds_separate_sam3_objects_in_memory(tmp_path: Path, monkeypatch) -> None:
    import sys
    import types
    from dataclasses import dataclass
    from typing import Any

    import torch

    @dataclass
    class InferenceMetadata:
        coco_image_id: int
        original_image_id: int
        original_category_id: int
        original_size: tuple[int, int]
        object_id: int
        frame_index: int
        is_conditioning_only: bool = False

    @dataclass
    class FindQueryLoaded:
        query_text: str
        image_id: int
        object_ids_output: list[int]
        is_exhaustive: bool
        query_processing_order: int = 0
        input_bbox: Any = None
        input_bbox_label: Any = None
        input_points: Any = None
        semantic_target: Any = None
        is_pixel_exhaustive: bool | None = None
        inference_metadata: Any = None

    @dataclass
    class Sam3Object:
        bbox: torch.Tensor
        area: float
        object_id: int
        frame_index: int
        segment: torch.Tensor
        is_crowd: bool
        source: str

    @dataclass
    class Sam3ImageRecord:
        data: Any
        objects: list[Any]
        size: tuple[int, int]

    @dataclass
    class Datapoint:
        find_queries: list[Any]
        images: list[Any]
        raw_images: list[Any]

    module = types.ModuleType("sam3.train.data.sam3_image_dataset")
    module.InferenceMetadata = InferenceMetadata
    module.FindQueryLoaded = FindQueryLoaded
    module.Object = Sam3Object
    module.Image = Sam3ImageRecord
    module.Datapoint = Datapoint
    monkeypatch.setitem(sys.modules, "sam3", types.ModuleType("sam3"))
    monkeypatch.setitem(sys.modules, "sam3.train", types.ModuleType("sam3.train"))
    monkeypatch.setitem(sys.modules, "sam3.train.data", types.ModuleType("sam3.train.data"))
    monkeypatch.setitem(sys.modules, "sam3.train.data.sam3_image_dataset", module)

    from radarseg_sam3.processed_dataset import ProcessedRadargramSam3Dataset

    processed, splits = _make_dataset(tmp_path)
    dataset = ProcessedRadargramSam3Dataset(
        processed,
        splits,
        "train",
        transforms=[],
        min_area=1,
    )
    item = dataset[0]
    assert len(item.images[0].objects) == 2
    assert item.find_queries[0].object_ids_output == [0, 1]
    assert item.images[0].objects[0].segment.dtype == torch.bool
    assert item.find_queries[0].is_exhaustive is True
