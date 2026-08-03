from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image as PILImage
from torch.utils.data import Dataset


REQUIRED_MANIFEST_COLUMNS = {
    "image_id",
    "image_path",
    "instance_mask_dir",
    "width",
    "height",
    "num_instances",
}


@dataclass(frozen=True)
class ProcessedRecord:
    image_id: str
    image_path: Path
    instance_mask_dir: Path
    width: int
    height: int
    num_instances: int


def _read_split_ids(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")
    ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not ids:
        raise ValueError(f"Split file is empty: {path}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Split file contains duplicate image IDs: {path}")
    return ids


def load_processed_records(
    processed_root: str | Path,
    splits_dir: str | Path,
    split: str,
    *,
    limit: int | None = None,
    seed: int = 42,
) -> list[ProcessedRecord]:
    """Load one benchmark split without copying or converting the dataset."""
    processed_root = Path(processed_root).expanduser().resolve()
    splits_dir = Path(splits_dir).expanduser().resolve()
    manifest_path = processed_root / "annotations" / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Processed manifest not found: {manifest_path}. "
            "Use the existing processed dataset from radargram_hyperbola_benchmark."
        )

    frame = pd.read_csv(manifest_path)
    missing = REQUIRED_MANIFEST_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing)}")
    frame["image_id"] = frame["image_id"].astype(str)
    if frame["image_id"].duplicated().any():
        duplicates = sorted(frame.loc[frame["image_id"].duplicated(), "image_id"].unique())
        raise ValueError(f"Manifest contains duplicate image IDs: {duplicates[:10]}")

    split_ids = _read_split_ids(splits_dir / f"{split}.txt")
    rows = frame.set_index("image_id", drop=False)
    unknown = [image_id for image_id in split_ids if image_id not in rows.index]
    if unknown:
        raise ValueError(
            f"Split '{split}' references IDs not present in the manifest: {unknown[:10]}"
        )

    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive when provided")
        if limit < len(split_ids):
            chosen = set(random.Random(seed).sample(split_ids, limit))
            split_ids = [image_id for image_id in split_ids if image_id in chosen]

    records: list[ProcessedRecord] = []
    for image_id in split_ids:
        row = rows.loc[image_id]
        records.append(
            ProcessedRecord(
                image_id=image_id,
                image_path=processed_root / str(row["image_path"]),
                instance_mask_dir=processed_root / str(row["instance_mask_dir"]),
                width=int(row["width"]),
                height=int(row["height"]),
                num_instances=int(row["num_instances"]),
            )
        )
    return records


def load_instance_mask_stack(
    record: ProcessedRecord,
    *,
    min_area: int = 1,
    strict_count: bool = True,
) -> np.ndarray:
    """Read the existing per-object PNG masks as a binary [N,H,W] array."""
    if min_area <= 0:
        raise ValueError("min_area must be positive")
    if not record.instance_mask_dir.is_dir():
        raise FileNotFoundError(f"Instance-mask directory not found: {record.instance_mask_dir}")

    mask_paths = sorted(record.instance_mask_dir.glob("*.png"))
    masks: list[np.ndarray] = []
    for path in mask_paths:
        with PILImage.open(path) as image:
            mask = np.asarray(image.convert("L"), dtype=np.uint8) > 0
        if mask.shape != (record.height, record.width):
            raise ValueError(
                f"Mask/image size mismatch for {path}: mask={mask.shape}, "
                f"expected={(record.height, record.width)}"
            )
        if int(mask.sum()) >= min_area:
            masks.append(mask.astype(np.uint8))

    if strict_count and len(mask_paths) != record.num_instances:
        raise ValueError(
            f"Manifest count mismatch for {record.image_id}: manifest={record.num_instances}, "
            f"files={len(mask_paths)}"
        )
    if not masks:
        return np.zeros((0, record.height, record.width), dtype=np.uint8)
    return np.stack(masks, axis=0)


def mask_to_xyxy_exclusive(mask: np.ndarray) -> tuple[float, float, float, float]:
    ys, xs = np.where(np.asarray(mask, dtype=bool))
    if xs.size == 0:
        raise ValueError("Cannot create a box from an empty mask")
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def stable_numeric_image_id(image_id: str) -> int:
    digest = hashlib.sha1(image_id.encode("utf-8")).digest()[:8]
    return int.from_bytes(digest, byteorder="big", signed=False) & ((1 << 63) - 1)


class ProcessedRadargramSam3Dataset(Dataset):
    """Native SAM 3 dataset adapter over the benchmark's processed files.

    The adapter reads ``manifest.csv``, ``<split>.txt``, the existing radargram
    image, and each existing object-mask PNG on demand. It creates SAM 3's
    ``Datapoint`` objects in memory; no COCO export and no duplicate dataset are
    written to disk.
    """

    def __init__(
        self,
        processed_root: str | Path,
        splits_dir: str | Path,
        split: str,
        transforms: Sequence[Any],
        *,
        prompt: str = "hyperbola",
        min_area: int = 4,
        max_ann_per_img: int = 200,
        training: bool = True,
        limit_ids: int | None = None,
        seed: int = 42,
        strict_manifest_count: bool = True,
    ) -> None:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        if max_ann_per_img <= 0:
            raise ValueError("max_ann_per_img must be positive")
        self.records = load_processed_records(
            processed_root,
            splits_dir,
            split,
            limit=limit_ids,
            seed=seed,
        )
        self.transforms = list(transforms)
        self.prompt = prompt.strip()
        self.min_area = int(min_area)
        self.max_ann_per_img = int(max_ann_per_img)
        self.training = bool(training)
        self.strict_manifest_count = bool(strict_manifest_count)
        self.curr_epoch = 0

    def __len__(self) -> int:
        return len(self.records)

    def set_curr_epoch(self, epoch: int) -> None:
        self.curr_epoch = int(epoch)

    def set_epoch(self, epoch: int) -> None:
        self.curr_epoch = int(epoch)

    def __getitem__(self, index: int):
        try:
            from sam3.train.data.sam3_image_dataset import (
                Datapoint,
                FindQueryLoaded,
                Image as Sam3ImageRecord,
                InferenceMetadata,
                Object as Sam3Object,
            )
        except ImportError as exc:  # pragma: no cover - external dependency
            raise RuntimeError(
                "The official facebookresearch/sam3 package with training extras is required"
            ) from exc

        record = self.records[index]
        if not record.image_path.is_file():
            raise FileNotFoundError(f"Radargram image not found: {record.image_path}")
        with PILImage.open(record.image_path) as source:
            image = source.convert("RGB")
        if image.size != (record.width, record.height):
            raise ValueError(
                f"Manifest image size mismatch for {record.image_id}: "
                f"file={image.size}, manifest={(record.width, record.height)}"
            )

        masks = load_instance_mask_stack(
            record,
            min_area=self.min_area,
            strict_count=self.strict_manifest_count,
        )
        if masks.shape[0] > self.max_ann_per_img:
            raise ValueError(
                f"{record.image_id} has {masks.shape[0]} valid instances, exceeding "
                f"max_ann_per_img={self.max_ann_per_img}"
            )

        objects = []
        for object_id, mask in enumerate(masks):
            bbox = torch.tensor(mask_to_xyxy_exclusive(mask), dtype=torch.float32)
            objects.append(
                Sam3Object(
                    bbox=bbox,
                    area=float(mask.sum()),
                    object_id=object_id,
                    frame_index=0,
                    segment=torch.from_numpy(mask.astype(bool, copy=False)),
                    is_crowd=False,
                    source="radargram_hyperbola_benchmark",
                )
            )

        numeric_id = stable_numeric_image_id(record.image_id)
        query = FindQueryLoaded(
            query_text=self.prompt,
            image_id=0,
            object_ids_output=list(range(len(objects))),
            is_exhaustive=True,
            query_processing_order=0,
            input_bbox=None,
            input_bbox_label=None,
            input_points=None,
            semantic_target=None,
            is_pixel_exhaustive=True,
            inference_metadata=InferenceMetadata(
                coco_image_id=numeric_id,
                original_image_id=numeric_id,
                original_category_id=1,
                original_size=(record.height, record.width),
                object_id=0 if objects else -1,
                frame_index=0,
                is_conditioning_only=False,
            ),
        )
        datapoint = Datapoint(
            find_queries=[query],
            images=[
                Sam3ImageRecord(
                    data=image,
                    objects=objects,
                    size=(record.height, record.width),
                )
            ],
            raw_images=[image.copy()],
        )
        for transform in self.transforms:
            datapoint = transform(datapoint, epoch=self.curr_epoch)
        return datapoint
