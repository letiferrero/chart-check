# Sequential SigLIP deployment handoff

Selected model: **10,000 synthetic images → real adaptation**, primary checkpoint
selected by **real-validation binary macro-F1**, epoch **17**. This is not the
real-only experiment or the secondary category-selected checkpoint.

## Artifact and provenance

- Source in the team's shared experiment folder:
  `sequential_10k_real_20261203/real_adaptation/best_binary.pt`.
- Source SHA256: `c36f896ce255a762dc563f835f213c48c4fb821d4a39942a6861d63512277b70`.
- Export: `siglip_sequential_10k_real_binary.pt` (about 85 MB).
- Export SHA256: `7bb053d8943066b63549f19c8bd3290327ba700545a28465ae5ab9b2872eb99d`.
- Public base: `google/siglip-base-patch16-384`, pinned revision
  `41aec1c83b32e0a6fca20ad88ba058aa5b5ea394`.
- Runtime: `transformers==5.22.1`; PyTorch, Pillow and project dependencies.

The export contains the last two trained encoder blocks, pooling/normalization,
and both heads. It excludes training images, credentials, optimizer and RNG state.
The original checkpoint must be exported, not loaded as EfficientNet:

```bash
PYTHONPATH=src uv run python scripts/export_siglip.py \
  /path/to/best_binary.pt /path/to/siglip_sequential_10k_real_binary.pt
```

## First local run

```bash
MODEL_PATH=/path/to/siglip_sequential_10k_real_binary.pt \
  uv run uvicorn chart_check.api.main:app --host 0.0.0.0 --port 8001

curl -F 'file=@/path/to/chart.png' http://localhost:8001/predict
```

The first load also downloads the pinned public base (~0.8 GB). Subsequent starts
reuse the Hugging Face cache. Provision writable persistent `HF_HOME` storage or
preload the pinned model and processor into the deployment image. Do not mount
Google Drive or put any Drive token in the service. Inference uses CPU and does
not require the training VM. Begin with one request at a time; measure latency
and peak memory before deciding the production resource settings.

## Existing bucket integration

Upload the export only after reviewing this integration, under a unique name:
`gs://charts_models/siglip_sequential_10k_real_binary.pt`.
Add `siglip_sequential_10k_real_binary` to the `SUPPORTED_MODELS` environment
variable **alongside the existing model names**. It is intentionally not enabled
in the default allowlist before the artifact is published and smoke-tested.
Redeploy the backend with the updated dependency lock, then verify `/models` and
send `/predict?model=siglip_sequential_10k_real_binary` before changing the
default. The existing EfficientNet remains the default in this change.

Update 2026-12-07: SigLIP is now the only model in the default allowlist and
the image's `DEFAULT_MODEL`. `efficientnet_b0_keras_synth10k_to_real` was
removed while the EfficientNet is retrained from scratch.

## Response semantics and frontend work

Existing fields remain available. SigLIP additionally returns:

- `binary_score`: sigmoid of the independent binary logit, not a category maximum.
- `is_misleading`: binary score >= 0.5.
- `top_categories`: the two highest-scoring categories when binary-positive;
  otherwise an empty list. These are rankings, not two confirmed issues.
- `issue_scores`: all 12 **conditional** category scores, in the agreed order.
- `warnings`: categories >= 0.5, suppressed when the binary decision is negative.

The current frontend ignores new fields. Jacopo must display the binary decision
explicitly and may display top-ranked categories separately from thresholded
warnings. Do not label scores as calibrated confidence. Do not infer the binary
decision from the absence of category warnings.

Preprocessing reproduces training: alpha composite onto white, official pinned
384-pixel processor, frozen-prefix float16 round trip followed by float32 tail.
Do not apply the EfficientNet 224-pixel/ImageNet preprocessing. No test threshold
was tuned and no model was retrained for deployment.

Measured held-out results (500 fixed real images): binary accuracy 0.886,
binary macro-F1 0.8675, binary ROC-AUC 0.9491. Category macro-F1 0.4665 and
Hit@1 0.7159 refer to the category head evaluated on truly misleading images,
not the binary-gated whole pipeline. Categories remain experimental.

## Handoff verification

The exported artifact was loaded on CPU and compared with the recorded training
`Tail` using the same pinned base and a generated chart. Maximum absolute error
across all 13 sigmoid scores: **0.0**. A real PNG upload through the FastAPI
endpoint returned HTTP 200 and retained both outputs. A single warm inference
took about 0.26 seconds on the local Mac with two CPU threads; this is not a
Cloud Run latency or throughput benchmark.

The shared experiment folder now has a `deployment/` subfolder for the exported
artifact. Keep the original training checkpoints unchanged.

## Update 2026-12-08: final A/B/C package and new bucket layout

Letizia's final handoff (`SigLIP-ABC-Jacopo.zip`, 112 files, every SHA-256 in
its `SHA256SUMS.json` checked) is in `gs://charts_models/siglip/shared_protocol/`.
It holds the following folders, each with its checkpoints, configs,
histories, predictions and metrics:

- `A_synthetic_only/`
- `B_real_only/`
- `C_sequential_synthetic_to_real/`
- `notebook/`

Its C `primary.pt` is the checkpoint served here: epoch 17, SHA-256
`c36f896c…2277b70`.

The serving file was exported again from that `primary.pt` with
`scripts/export_siglip.py`. It holds the same 47 tensors and metadata as the
previous export. Only the archive bytes differ: SHA-256
`c93ea29ea861a9c90b05eb5a91255e87b13f5133681124855c82473a1044e37b`.

The file has moved to
`gs://charts_models/siglip/siglip_sequential_10k_real_binary/siglip_sequential_10k_real_binary.pt`.
It is named after its folder, so the model id (`siglip_sequential_10k_real_binary`,
the default) is unchanged.

The following earlier objects were deleted from `charts_models`:

- the old root file `siglip_sequential_10k_real_binary.pt`;
- `siglip_base_224_misviz_1708_396_500/`;
- `siglip_base_224_misviz_1708_396_500_cpu/`, which was trained on the old
  1708/396/500 split.

A and B are not served. Their checkpoints need an adapter in
`export_siglip.py`, which accepts only C's stage and hash.
