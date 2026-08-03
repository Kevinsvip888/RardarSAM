# Native SAM 3 instance fine-tuning for radargram hyperbolae

This standalone project fine-tunes the **official Meta SAM 3 detector and mask-query head** using the processed dataset already created by `radargram_hyperbola_benchmark`.

**It does not export, copy, hard-link, or recreate your dataset.** The dataset adapter reads these existing files directly at training time:

```text
dataset/processed/
  annotations/manifest.csv
  images/*.png
  instance_masks/<image_id>/*.png

dataset/splits/
  train.txt
  val.txt
  test.txt
```

Every object PNG remains a separate ground-truth instance. The adapter creates SAM 3 `Datapoint`, object, box, and query targets in memory, then the native SAM 3 Hungarian matcher assigns separate model queries to separate hyperbolae.

## Included

- Direct adapter for your existing `manifest.csv`, split files, images, and object-mask PNGs.
- Native SAM 3 box L1, GIoU, query classification, mask focal, and mask Dice losses.
- Negative supervision for unmatched queries.
- Tiny 16-image overfit configuration.
- Frozen-backbone warm-up and partial-backbone fine-tuning stages.
- Aspect-ratio-preserving resize and square padding rather than radargram stretching.
- Single-forward-pass score/mask threshold sweeps.
- Mask AP, AP50, AP75, average recall, instance precision/recall/F1, matched IoU, and count MAE.
- Original-size per-instance mask and pixel-coordinate export.
- Dataset validation and unit tests.

## 1. Install

SAM 3 requires its official training package and checkpoint access.

```bash
git clone https://github.com/facebookresearch/sam3.git
pip install -e "./sam3[train]"
pip install -e "./sam3_instance_finetune[dev]"
hf auth login
```

The BPE vocabulary is in the official repository:

```text
sam3/assets/bpe_simple_vocab_16e6.txt.gz
```

## 2. Validate your existing processed dataset

Run this from the directory containing both projects, or provide absolute paths:

```bash
python sam3_instance_finetune/scripts/validate_setup.py \
  --processed-root radargram_hyperbola_benchmark/dataset/processed \
  --splits-dir radargram_hyperbola_benchmark/dataset/splits \
  --require-sam3
```

No files are written into the dataset.

## 3. Mandatory tiny-set overfit test

The overfit config directly selects 16 training images and 8 validation images from your existing split files. It does not make a subset copy.

```bash
python sam3_instance_finetune/scripts/train.py \
  --config sam3_instance_finetune/configs/overfit.yaml \
  --processed-root radargram_hyperbola_benchmark/dataset/processed \
  --splits-dir radargram_hyperbola_benchmark/dataset/splits \
  --bpe-path sam3/assets/bpe_simple_vocab_16e6.txt.gz \
  --num-gpus 1
```

Do not start a long run until this tiny subset reaches high training instance recall and matched IoU. Failure to overfit usually indicates an installation, annotation, matching, or upstream compatibility issue.

## 4. Staged training

### Stage 1: query decoder and mask-head warm-up

```bash
python sam3_instance_finetune/scripts/train.py \
  --config sam3_instance_finetune/configs/stage1_heads.yaml \
  --processed-root radargram_hyperbola_benchmark/dataset/processed \
  --splits-dir radargram_hyperbola_benchmark/dataset/splits \
  --bpe-path sam3/assets/bpe_simple_vocab_16e6.txt.gz \
  --num-gpus 1
```

### Stage 2: low-rate vision-backbone fine-tuning

```bash
python sam3_instance_finetune/scripts/train.py \
  --config sam3_instance_finetune/configs/stage2_partial.yaml \
  --processed-root radargram_hyperbola_benchmark/dataset/processed \
  --splits-dir radargram_hyperbola_benchmark/dataset/splits \
  --bpe-path sam3/assets/bpe_simple_vocab_16e6.txt.gz \
  --initial-checkpoint outputs/sam3_instance/stage1_heads/checkpoints/checkpoint.pt \
  --num-gpus 1
```

`--initial-checkpoint` loads Stage 1 model weights and starts a new optimizer. Use `--resume-from` only to continue an interrupted run with optimizer and scheduler state.

The text backbone remains frozen. Presence supervision is disabled because the current processed benchmark is assumed to contain exhaustively annotated positive radargrams rather than a verified negative-image set. Evaluation therefore uses native query confidence without multiplying by an untrained presence score.

## 5. Direct instance evaluation

The evaluator reads the same processed object masks directly. Each image receives one SAM 3 forward pass; threshold combinations are evaluated afterward without rerunning the model.

```bash
python sam3_instance_finetune/scripts/evaluate.py \
  --checkpoint outputs/sam3_instance/stage2_partial/checkpoints/checkpoint.pt \
  --bpe-path sam3/assets/bpe_simple_vocab_16e6.txt.gz \
  --processed-root radargram_hyperbola_benchmark/dataset/processed \
  --splits-dir radargram_hyperbola_benchmark/dataset/splits \
  --split val \
  --score-thresholds 0.05,0.1,0.2,0.3,0.4,0.5 \
  --mask-thresholds 0.4,0.5,0.6 \
  --output-dir outputs/sam3_instance/threshold_sweep
```

The selected thresholds and all metrics are saved in `threshold_sweep.json`.

## 6. Prediction and coordinate export

```bash
python sam3_instance_finetune/scripts/predict.py \
  --checkpoint outputs/sam3_instance/stage2_partial/checkpoints/checkpoint.pt \
  --bpe-path sam3/assets/bpe_simple_vocab_16e6.txt.gz \
  --input-root radargram_hyperbola_benchmark/dataset/processed/images \
  --output-root outputs/predictions/sam3_instance \
  --score-threshold 0.3 \
  --mask-threshold 0.5
```

For each input image, prediction writes:

```text
overlay.png
mask_all_pred.png
objects/object_001_pred.png
coordinates/object_001_pixels.csv
prediction.json
```

All masks and coordinates are restored to the original radargram dimensions.

## Data and training safeguards

- Every visible hyperbola should have its own object-mask PNG. Supervision is marked exhaustive, so an unlabeled object would be treated as a false positive.
- The adapter verifies manifest columns, split membership, image dimensions, mask dimensions, duplicate IDs, and manifest instance counts.
- Boxes are computed from the original binary object masks with exclusive right/bottom coordinates.
- Horizontal flipping and mild intensity augmentation are used; vertical flipping and arbitrary rotation are intentionally excluded.
- Epoch validation computes native instance losses at a fixed path. Full AP/F1 threshold sweeps are separate to keep validation practical.

## Tests

```bash
cd sam3_instance_finetune
pytest -q
ruff check .
```
