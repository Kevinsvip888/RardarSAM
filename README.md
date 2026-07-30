# SAM3 Hyperbola Fine-Tuning

A focused, readable project for fine-tuning **SAM3** with LoRA adapters on GPR radargram hyperbola masks.

The project intentionally contains **only SAM3-related code**. It is designed to read the processed dataset structure produced by your existing `radargram_hyperbola_benchmark` project:

```text
dataset/processed/
  images/
  semantic_masks/
  instance_masks/
  annotations/manifest.csv

dataset/splits/
  train.txt
  val.txt
  test.txt
```

The manifest must include these columns:

```text
image_id,image_path,semantic_mask_path,instance_mask_dir,width,height,num_instances
```

Each `instance_mask_dir` should contain one binary PNG per hyperbola instance, for example:

```text
dataset/processed/instance_masks/<image_id>/object_001.png
dataset/processed/instance_masks/<image_id>/object_002.png
```

## What this project trains

The training code uses the same high-level idea as the GeoPlanAgent SAM3-LoRA fine-tune:

- The SAM3 base model is loaded from Hugging Face.
- LoRA adapters are applied to `q_proj`, `k_proj`, `v_proj`, `o_proj`, `fc1`, and `fc2` modules.
- `mask_embedder`, `presence_head`, and `semantic_projection` are saved/trained with the adapter when those modules exist in the model.
- The fixed prompt is configurable; the default is `radar hyperbola`.
- The main training target is the **semantic head**: the union of all hyperbola instance masks.
- If the installed SAM3 implementation exposes instance proposal tensors (`pred_masks`, `pred_logits`, `presence_logits`), the code also adds optional multi-instance supervision.

The most stable prediction path is:

```text
SAM3 semantic probability map
  -> threshold
  -> small-component cleanup
  -> connected-component splitting
  -> practical instance masks
```

This is deliberately simple and robust. If many hyperbolae touch, replace the connected-component splitter in `src/sam3_hyperbola/postprocess.py` with a domain-specific splitter such as skeletonization plus curve fitting.

## Installation

```bash
cd sam3_hyperbola_finetune
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

SAM3 is gated on Hugging Face. Accept the model license, then set a token:

```bash
export HF_TOKEN=hf_xxx
```

## 1. Check dataset paths

```bash
python scripts/check_dataset.py \
  --processed-root /path/to/dataset/processed \
  --splits-dir /path/to/dataset/splits \
  --check-pixels
```

`--check-pixels` opens every image and mask, checks sizes, and catches empty instance masks. You can omit it for a faster path-only check.

## 2. Train SAM3-LoRA

Edit `configs/sam3_lora.yaml`, especially:

```yaml
data:
  processed_root: /path/to/dataset/processed
  splits_dir: /path/to/dataset/splits
```

Then run:

```bash
python scripts/train_sam3_lora.py --config configs/sam3_lora.yaml
```

To resume:

```bash
python scripts/train_sam3_lora.py --config configs/sam3_lora.yaml --resume
```

Important outputs:

```text
outputs/sam3_lora_hyperbola/
  best_adapter/          # best validation semantic IoU adapter
  latest_adapter/        # latest adapter for resume
  trainer_state.pt       # optimizer/scheduler state for resume
  history.json
  best_metrics.json
  config_used.yaml
```

## 3. Evaluate

```bash
python scripts/evaluate_sam3_lora.py \
  --config configs/sam3_lora.yaml \
  --adapter outputs/sam3_lora_hyperbola/best_adapter \
  --split test
```

The evaluator reports semantic metrics and practical instance metrics. The instance metrics are based on connected components from the semantic prediction, not a full COCO AP evaluation.

## 4. Predict and export instance masks

```bash
python scripts/predict_sam3_lora.py \
  --config configs/sam3_lora.yaml \
  --adapter outputs/sam3_lora_hyperbola/best_adapter \
  --split test \
  --output-dir outputs/predictions/sam3_lora_hyperbola
```

For every image, prediction writes:

```text
outputs/predictions/sam3_lora_hyperbola/<image_id>/
  mask_all_pred.png
  overlay.png
  prediction.json
  objects/object_001_pred.png
  coordinates/object_001_pixels.csv
```

The JSON file contains object boxes, foreground pixel counts, mask paths, and coordinate CSV paths.

## Notes for radargrams

- Use `data.image_mode: grayscale_to_rgb` if your radargram PNGs are grayscale and you want explicit channel replication.
- The default augmentations are conservative: horizontal flips, small shifts/scales, brightness/contrast/gamma, Gaussian noise, and mild blur.
- Vertical flips, arbitrary rotations, perspective transforms, and elastic deformation are avoided because they can break radargram geometry.
- For very thin hyperbola labels, consider slightly dilating your annotation masks before training. One-pixel-wide masks can make IoU unstable.
- For cross-validation, group images by simulation/survey/source so that patches from the same radargram do not leak across train and validation splits.

## Code map

```text
src/sam3_hyperbola/config.py       YAML config dataclasses and validation
src/sam3_hyperbola/data.py         processed dataset reader
src/sam3_hyperbola/augment.py      conservative radargram augmentations
src/sam3_hyperbola/modeling.py     SAM3 + LoRA construction/loading/saving
src/sam3_hyperbola/losses.py       semantic and optional instance losses
src/sam3_hyperbola/engine.py       train/evaluate/predict loops
src/sam3_hyperbola/postprocess.py  thresholding and connected-component splitting
src/sam3_hyperbola/io.py           prediction export helpers
scripts/check_dataset.py           dataset validation
scripts/train_sam3_lora.py         training entry point
scripts/evaluate_sam3_lora.py      evaluation entry point
scripts/predict_sam3_lora.py       prediction/export entry point
```
