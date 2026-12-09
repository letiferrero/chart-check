# charts_models: Chart Check models

The bucket has one folder per model family. All three families were evaluated on the same shared split:

- real images: 1,708 train, 395 validation and the same 500-image test (`real/validation/34` excluded; real manifest SHA-256 `4c6dd7d8…226e`);
- synthetic images: the shared 10k synthetic training set and 1,858 synthetic validation images.

The website (Cloud Run, project `chart-check-jp`) serves one model per family. A model's id is the name of the folder that holds its single model file.

> **Since 2026-12-09 the website no longer reads this bucket.** Its project's billing is off, so every download is refused (403).
> The four files the site uses were copied, with the same paths, to the private bucket `gs://chart-check-jp-models`
> (project `chart-check-jp`, read by the Cloud Run service account): SigLIP, CNN and the chart detector byte for byte
> (SHA-256 as recorded in the deployment docs), EfficientNet exported again from its recorded checkpoint with
> `scripts/export_efficientnet.py` (same logits). The archives (`shared_protocol/` folders) are only here.

| Path | Contents | On the website |
|---|---|---|
| `siglip/siglip_sequential_10k_real_binary/` | SigLIP C: 10k synthetic, then real; epoch 17 | **yes, the default** |
| `siglip/shared_protocol/` | Letizia's SigLIP A/B/C package: checkpoints, configs, histories, predictions, metrics, notebook | no (archive) |
| `efficientnet_b0/efficientnet_b0_sequential_10k_real/` | EfficientNet-B0 C: 10k synthetic, then real; epoch 27 | **yes** |
| `efficientnet_b0/shared_protocol/` | EfficientNet-B0 A/B/C run `v1_seed42` (all checkpoints, histories, predictions, metrics, figures) and code snapshot | no (archive) |
| `cnn_from_scratch/cnn_from_scratch_real_only/` | CNN from scratch B (real only); epoch 27 | **yes** |
| `cnn_from_scratch/shared_protocol/` | CNN A/B/C archive: Diogo's A and C packages (checkpoints, histories, predictions, metrics, figures, notebooks, final backups) and B's experiment record | no (archive) |
| `chart_detector/efficientnet_b0_chart_detector_bin/` | Chart / not-chart filter used before every analysis | **yes**, used by the website (`CHART_DETECTOR`) |

Test-set binary macro-F1 at threshold 0.5:

| Family | Synthetic only (A) | Real only (B) | Synthetic → real (C) |
|---|---|---|---|
| SigLIP | 0.561 | 0.862 | **0.867** |
| EfficientNet-B0 | 0.454 | 0.760 | **0.785** |
| CNN from scratch | 0.538 | **0.756** | 0.699 |

How each served model was made and checked is described in the repository (github.com/letiferrero/chart-check):

- `docs/siglip_deployment.md`
- `docs/efficientnet_deployment.md`
- `docs/cnn_deployment.md`

Experiment results are in `results/`.

Each `shared_protocol/` folder has its own README that says where A, B and C's checkpoints and results are.

Do not move or rename the served files: the website looks them up by these paths. Deleted objects stay recoverable for 7 days (soft delete).
