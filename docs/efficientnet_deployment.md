# EfficientNet-B0 C (synthetic → real) deployment

Selected model: EfficientNet-B0 C. It starts from ImageNet weights, is
trained on the 10,000 shared synthetic charts, then on the 1,708 real
training charts. The checkpoint was selected by real-validation binary
macro-F1, at epoch **27** of the real fine-tuning (run `v1_seed42`). Of the
three EfficientNet versions (A synthetic-only, B real-only, C), C scored best
on the shared real test:

- binary macro-F1 0.785;
- ROC-AUC 0.881;
- specificity 0.690;
- conditional category macro-F1 0.400.

C vs B is not statistically significant (McNemar p = 0.26). See
`results/efficientnet_b0_shared_protocol/README.md`.

## Artifact and provenance

- **Source checkpoint:** `runs/v1_seed42/sequential/real_adaptation/best_primary.weights.h5`.
  - Location: `gs://charts_models/efficientnet_b0/shared_protocol/v1_seed42/`.
  - SHA256: `e9a103050d85f516b232259ff5a87d2a599c7d58cd09d95ab294933d2b959ec0`.
    The same value is recorded in that phase's `COMPLETE.json`.
- **Why the checkpoint needs an export step:** the training wrapped the
  backbone in a custom layer that always runs it in inference mode, and saved
  only the weights. The API loads `.keras` files with `safe_mode`, which
  refuses custom layers.
- **What the export does:** `scripts/export_efficientnet.py` rebuilds the
  same network from standard Keras layers only:

  ```
  EfficientNetB0 (ImageNet variant, with its input rescaling)
  → global average pooling
  → dropout
  → Dense(1) and Dense(12) concatenated into 13 logits
  ```

  It then copies the weights and stops unless:
  - the checkpoint hash matches;
  - the new model gives exactly the training model's logits;
  - the saved file does too.

  ```bash
  uv run python scripts/export_efficientnet.py best_primary.weights.h5 \
      efficientnet_b0_sequential_10k_real.keras
  ```

- **Export:** `efficientnet_b0_sequential_10k_real.keras` (17 MB).
  - SHA256: `534f78a8deb2c63a331a708fce26b1a497c2ac95b8eff3762098ec2350cf272e`.
  - In the bucket as
    `gs://charts_models/efficientnet_b0/efficientnet_b0_sequential_10k_real/efficientnet_b0_sequential_10k_real.keras`.
- **End-to-end check:** on the 500 shared real test images, the served model
  (the API's own loading and preprocessing, on CPU) matches the probabilities
  the evaluation saved on the training GPU:
  - largest difference 6.5e-5;
  - no binary decision changes.

## Serving

- **Recognition:** `load_model` recognizes the model by its Keras name,
  `efficientnet_b0_sequential_10k_real` (`src/chart_check/api/efficientnet.py`).
- **Preprocessing:** the repository's `prepare_image`, which is the same as
  in training:
  - alpha composite onto white;
  - pad to 224×224 on white, proportions kept, Lanczos resampling;
  - pixels left in 0..255, because the model normalizes them itself.
- **Output:** 13 logits, the binary one first, then the 12 categories in the
  agreed order. As for SigLIP and the CNN, the category head was trained only
  on truly misleading images. The response therefore has
  `category_score_type: "conditional_on_misleading"`, and warnings and
  `top_categories` appear only when `binary_score` >= 0.5.
- **Model menu:** in the frontend it appears as "Vision model (EfficientNet)".
