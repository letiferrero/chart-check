# EfficientNet-B0 on the shared protocol: experiments A, B and C

The EfficientNet-B0 experiments, rerun with the team's shared protocol. This is the same data and split, the same 500-image real test and the same metrics as SigLIP and the scratch CNN. Run id `v1_seed42`, seed 42, Vertex Workbench Tesla P4, 7 December 2026.

| Model | Training | Selected checkpoint |
|---|---|---|
| **A**, synthetic-only | ImageNet → 10,000 shared synthetic | C's synthetic-stage checkpoint (epoch 6); selected on the 1,858 synthetic validation images; no extra training |
| **B**, real-only | ImageNet → 1,708 real | head warm-up epoch 46, which is also epoch 0 of the real fine-tuning; selected on 395 real validation images |
| **C**, synthetic → real | ImageNet → 10,000 synthetic → 1,708 real | real fine-tuning epoch 27; selected on 395 real validation images |

## Results on the shared real test (500 charts, 345 misleading, threshold 0.5)

| | Binary macro-F1 | ROC-AUC | Specificity | Category macro-F1 (conditional) | Hit@1 |
|---|---|---|---|---|---|
| A | 0.454 | 0.488 | 0.200 | 0.134 | 0.249 |
| B | 0.760 | 0.866 | 0.632 | 0.365 | 0.664 |
| C | **0.785** | **0.881** | **0.690** | **0.400** | 0.652 |

- **A is at chance level on real charts.** Synthetic-only training does not transfer.
- **B and C are far above A** (paired bootstrap and exact McNemar, p < 1e-4).
- **C vs B is not significant.**
  - Binary macro-F1: +0.025, 95% CI [−0.010, +0.060]; McNemar p = 0.26.
  - Category macro-F1: +0.035, 95% CI [−0.048, +0.123].
  - On validation the order was reversed.
- **On the same test, SigLIP scores higher** (binary macro-F1 B 0.862, C 0.867) and shows the same A ≪ B ≲ C pattern.

## Setup

- **Architecture:** Keras `EfficientNetB0` with ImageNet weights → global average pooling → dropout 0.2 → `Dense(1)` binary logit plus `Dense(12)` category logits.
- **Objective:** unweighted binary BCE plus a category BCE computed only on images that are truly misleading.
- **Phases:**
  - head warm-up: backbone frozen, Adam 1e-3;
  - partial fine-tuning: `block6*`, `block7*` and `top_conv`, Adam 1e-5.
- **BatchNorm** is frozen in every phase.
- **Selection:** validation binary macro-F1 at threshold 0.5. Each phase runs at most 50 epochs, with patience 20.
- **Preprocessing:** identical to `chart_check.preprocessing.prepare_image`.

## Contents

| Path | What it holds |
|---|---|
| `../../notebooks/efficientnet_b0_shared_protocol/EfficientNet_B0_final_A_B_C.ipynb` | Final executed report, ordered A → B → C, with comparison, 12 categories, statistics, failures, CAM and SigLIP. Run All only reads saved results; first-run steps are commented out. |
| `../../notebooks/efficientnet_b0_shared_protocol/00_…04_…` | Verification and per-experiment working notebooks. |
| `code/effnet_aligned/` | Shared package: protocol loading and checks, preprocessing, model, losses, metrics, training loop, evaluation, reporting. |
| `code/build_*.py`, `code/interpretations.json` | Generators for the notebooks. |
| `configs/aligned_v1.json` | Every setting, in one file. |
| `runs/v1_seed42/{sequential,real_only}/<phase>/` | Per phase: `COMPLETE.json` (selected epochs, checkpoint SHA-256, parameter counts), `history.csv`, per-epoch validation JSON, `phase_info.json`. |
| `runs/v1_seed42/{synthetic_only,real_only,sequential}/evaluation*/` | Ordered predictions (`.npz`) and full metric reports per split; primary and secondary checkpoints. |
| `runs/v1_seed42/comparison/` | A/B/C comparison table. |
| `runs/v1_seed42/figures/` | 20 slide-ready figures. |
| `model_summary.txt`, `verification_report.json` | Keras summary; 53 controlled checks and 34 protocol checks. |
| `reference/siglip_final_20261207/` | SigLIP final results, copied unchanged. Same real manifest SHA-256. |

**Weights are not in Git.** They are in `gs://charts_models/efficientnet_b0/shared_protocol/v1_seed42/` (MD5-verified; code snapshot in `gs://charts_models/efficientnet_b0/shared_protocol/workspace_snapshot_20261207/`), with SHA-256 values recorded in each `COMPLETE.json`. To load a model, rebuild it with `effnet_aligned.model.build_model(weights="imagenet")`, then call `model.load_weights(...)`.

The backup was first written to `gs://charts_models/efficientnet_aligned/` (the path recorded in `runs/v1_seed42/provenance.json`) and moved, MD5-verified, to `gs://charts_models/efficientnet_b0/shared_protocol/` on 8 December 2026. The served model C is `gs://charts_models/efficientnet_b0/efficientnet_b0_sequential_10k_real/` (see `docs/efficientnet_deployment.md`).
