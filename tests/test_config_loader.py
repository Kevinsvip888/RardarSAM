from __future__ import annotations

from pathlib import Path

from radarseg_sam3.config_loader import load_merged_config


def test_stage_configs_merge_with_base() -> None:
    config_root = Path(__file__).resolve().parents[1] / "configs"
    overfit = load_merged_config(config_root / "overfit.yaml")
    stage1 = load_merged_config(config_root / "stage1_heads.yaml")
    stage2 = load_merged_config(config_root / "stage2_partial.yaml")
    assert stage1.trainer.model._target_ == "radarseg_sam3.modeling.build_hyperbola_sam3_image_model"
    assert stage1.trainer.data.train.dataset._target_.endswith("ProcessedRadargramSam3Dataset")
    assert "backbone.vision_backbone.*" in list(stage1.trainer.model.freeze_patterns)
    assert list(stage2.trainer.model.freeze_patterns) == ["backbone.language_backbone.*"]
    assert overfit.trainer.data.train.dataset.limit_ids == 16
    assert overfit.trainer.data.val.dataset.limit_ids == 8
    assert stage2.paths.processed_root == "dataset/processed"
    assert stage2.paths.splits_dir == "dataset/splits"
