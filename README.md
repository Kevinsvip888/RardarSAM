# Native SAM 3 instance fine-tuning for radargram hyperbolae

This standalone subproject fine-tunes the **official Meta SAM 3 detector and mask-query head** on the processed dataset produced by the parent `radargram_hyperbola_benchmark` project.

It deliberately does **not** replace SAM 3 with a binary semantic decoder. Every hyperbola remains a separate ground-truth mask, Hungarian matching assigns different objects to different SAM 3 queries, matched queries receive box/focal/Dice losses, and unmatched queries receive negative classification supervision.

## What is included

- A deterministic converter from the benchmark manifest and object-mask folders to split-specific COCO files accepted by Meta's `Sam3ImageDataset`.
- Native SAM 3 fine-tuning configs with mask, box, GIoU, and query-classification losses.
- An overfit diagnostic, frozen-backbone warm-up, and partial-backbone fine-tuning stage.
- Mask AP, AP50, AP75, precision, recall, F1, matched IoU, count MAE, and optimized score/mask threshold sweeps.
- Original-size prediction export with one PNG and coordinate CSV per instance.
- Unit tests for RLE conversion, boxes, split isolation, matching, NMS, and empty predictions.

## 1. Install

SAM 3 currently requires Python 3.12+, a CUDA-capable system, and the official gated checkpoint.

```bash
git clone https://github.com/facebookresearch/sam3.git
pip install -e "./sam3[train]"
pip install -e "./sam3_instance_finetune[dev]"
hf auth login
```

The first training run downloads the official image checkpoint unless `--initial-checkpoint` is supplied. The language BPE file is included in the official repository at `sam3/assets/bpe_simple_vocab_16e6.txt.gz`.

## 2. Export the existing processed dataset

From the parent benchmark repository root:

```bash
python sam3_instance_finetune/scripts/export_dataset.py \
  --processed-root dataset/processed \
  --splits-dir dataset/splits \
  --output-root dataset/sam3_hyperbola \
  --materialize hardlink
```

`hardlink` avoids duplicating image bytes and automatically falls back to copying across filesystems. Object masks are exported as lossless COCO RLE, which is safer than polygons for thin hyperbola responses.

Validate the export:

```bash
python sam3_instance_finetune/scripts/validate_setup.py \
  --dataset-root dataset/sam3_hyperbola \
  --require-sam3
```

## 3. Mandatory tiny-set overfit test

Create a deterministic 16-image training subset and a small validation subset:

```bash
python sam3_instance_finetune/scripts/export_dataset.py \
  --processed-root dataset/processed \
  --splits-dir dataset/splits \
  --output-root dataset/sam3_hyperbola_overfit \
  --limit-train 16 \
  --limit-val 8 \
  --limit-test 8 \
  --materialize hardlink
```

Train only the detector/query/mask heads:

```bash
python sam3_instance_finetune/scripts/train.py \
  --config sam3_instance_finetune/configs/overfit.yaml \
  --bpe-path /path/to/sam3/assets/bpe_simple_vocab_16e6.txt.gz \
  --num-gpus 1
```

Do not start a long run until this tiny set reaches very high training recall and matched IoU. Failure here indicates an installation, annotation, or upstream compatibility issue rather than insufficient loss weight.

## 4. Staged training

### Stage 1: detector and mask-head warm-up

```bash
python sam3_instance_finetune/scripts/train.py \
  --config sam3_instance_finetune/configs/stage1_heads.yaml \
  --bpe-path /path/to/sam3/assets/bpe_simple_vocab_16e6.txt.gz \
  --num-gpus 1
```

### Stage 2: unfreeze the vision backbone at a low learning rate

```bash
python sam3_instance_finetune/scripts/train.py \
  --config sam3_instance_finetune/configs/stage2_partial.yaml \
  --bpe-path /path/to/sam3/assets/bpe_simple_vocab_16e6.txt.gz \
  --initial-checkpoint outputs/sam3_instance/stage1_heads/checkpoints/checkpoint.pt \
  --num-gpus 1
```

The text backbone remains frozen. The default config uses 200 native SAM 3 queries, sampled mask focal/Dice loss, box L1/GIoU loss, exhaustive unmatched-query classification, bfloat16, activation checkpointing inherited from SAM 3, and effective batch size four through gradient accumulation.

The presence head is intentionally disabled because the current processed benchmark contains positive samples but no verified negative radargrams. Inference and validation therefore use query confidence directly instead of multiplying it by an untrained presence score.

## 5. Optimized instance evaluation

The sweep performs **one GPU forward pass per image**. It then evaluates all requested score/mask threshold combinations on CPU, avoiding repeated SAM 3 inference.

```bash
python sam3_instance_finetune/scripts/evaluate.py \
  --checkpoint outputs/sam3_instance/stage2_partial/checkpoints/checkpoint.pt \
  --bpe-path /path/to/sam3/assets/bpe_simple_vocab_16e6.txt.gz \
  --dataset-root dataset/sam3_hyperbola \
  --split val \
  --score-thresholds 0.05,0.1,0.2,0.3,0.4,0.5 \
  --mask-thresholds 0.4,0.5,0.6 \
  --output-dir outputs/sam3_instance/threshold_sweep
```

The best setting is written to `threshold_sweep.json`. Select checkpoints using mask AP/F1 rather than semantic Dice.

## 6. Predict and export per-instance coordinates

```bash
python sam3_instance_finetune/scripts/predict.py \
  --checkpoint outputs/sam3_instance/stage2_partial/checkpoints/checkpoint.pt \
  --bpe-path /path/to/sam3/assets/bpe_simple_vocab_16e6.txt.gz \
  --input-root dataset/processed/images \
  --output-root outputs/predictions/sam3_instance \
  --score-threshold 0.3 \
  --mask-threshold 0.5
```

Each image receives `overlay.png`, `mask_all_pred.png`, individual masks, per-instance pixel-coordinate CSV files, and `prediction.json`, all in the original radargram coordinate system.

## Important safeguards

- Every visible target should have an object mask. The exporter marks category supervision as exhaustive, so unlabeled targets would be treated as false positives.
- Aspect ratio is preserved during training: images are resized by scale and padded to 1008 square instead of being stretched.
- The official SAM 3 checkpoint is loaded by the native builder. Stage 2 loads the Stage 1 model weights but starts a fresh optimizer; `--resume-from` is reserved for continuing an interrupted run with optimizer state.
- Evaluation defaults to `use_presence=false`, matching training.
- Full threshold sweeps are separate from epoch validation; the training config validates every few epochs at a fixed postprocessing path to keep training practical.

## Tests

```bash
cd sam3_instance_finetune
pytest -q
ruff check .
```
