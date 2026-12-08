# CNN from scratch (real only) deployment

Selected model: the CNN trained from random weights on the 1,708 real
training images only (no synthetic data), checkpoint selected by
real-validation binary macro-F1, epoch **27**.

## Artifact and provenance

- Source, in the team's Drive: `data-chart-check/experiments/diogo/
  cnn-from-scratch-real-only/`, files `model/architecture.json`
  (SHA256 `4fb9af6f…d92336`) and `checkpoints/best_binary.weights.h5`
  (SHA256 `4937b38c…f43c00`, the same file as `epoch_027_14085c97.weights.h5`).
- The training saved the architecture and the weights apart, so the API could
  not load them as they are. `scripts/export_cnn.py` joins them into one file:

  ```bash
  uv run python scripts/export_cnn.py architecture.json best_binary.weights.h5 \
      cnn_from_scratch_real_only.keras
  ```

  It loads every layer's weights by name (a missing layer is an error, not a
  warning), checks the weights fingerprint the training recorded for the
  selected model (`bd4614e1…5e04e`, `frozen_evaluation_protocol.json`), and
  leaves out the Adam state: 19.7 MB instead of 58.7 MB.
- Export: `cnn_from_scratch_real_only.keras`, SHA256
  `b7933597349a6b63b130fdf53d65f6f026f021128d1f24e35ce108b62f71ef2a`.
  Kept in the Drive folder's `deployment/` subfolder and in the bucket as
  `gs://charts_models/cnn_from_scratch/cnn_from_scratch_real_only/cnn_from_scratch_real_only.keras`.

## Serving

`load_model` recognizes the model by its Keras name, `cnn_from_scratch_real_only`
(`src/chart_check/api/cnn.py`). Preprocessing is the training's frozen
`preprocess_real_image_aligned`: alpha composite onto white, resize to fit
224×224 (bilinear, antialiased, proportions kept), centred on white padding,
pixels in [0, 1]. Do not apply the EfficientNet or SigLIP preprocessing.

The model gives 13 logits: the binary one first, then the 12 categories in
the agreed order. As for SigLIP, the category head was trained only on truly
misleading images, so the response has `category_score_type:
"conditional_on_misleading"`, and warnings and `top_categories` appear only
when `binary_score` >= 0.5.

## Trying it before the bucket

`docker compose up --build` mounts `models/local/` read-only: each subfolder
holding one `.keras` or `.pt` file is offered under the subfolder's name, next
to the bucket's models. Put the export in
`models/local/cnn_from_scratch_real_only/`.
