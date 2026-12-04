# SigLIP experiments: review guide

Start with [the complete notebook](../04_siglip_complete.ipynb). It records the synthetic-only, real-only, and sequential 10k synthetic-to-real studies, including frozen-head warm-up, partial encoder fine-tuning, saved results, and twelve-category error analysis.

## Files for code review

- `recorded_source/`: source snapshots extracted directly from the notebook. `run.py` covers the original synthetic-only study; `real_only.py` covers real-only preparation/training/testing; `sequential.py` covers synthetic pretraining followed by real adaptation. `metrics.py` contains evaluation definitions.
- `results/`: small configuration, completion, history and metric snapshots already embedded in the notebook, plus the category analysis table and summary. These are recorded artifacts, not new measurements.
- `notebook_report_cells.py`: compact static-review view of notebook report/recovery cells. Large embedded dictionaries and image payloads are omitted. Use the notebook for ordered execution; this file is not a standalone launcher.
- `SHA256SUMS.json`: hashes of the extracted artifacts and the notebook as retrieved from the verified shared copy.

Weights, raw datasets, pooled features, token caches and credentials are deliberately external. The notebook links to the team Drive experiment folder and explains checkpoint restoration. GitHub does not grant access to restricted Drive files. Embedded figures are illustrative dataset examples, not additional training data.

## Study protocols

| Study | Train | Validation | Real test |
|---|---|---|---|
| Synthetic-only | 46,164 original synthetic train images | 1,858 synthetic diagnostic images; 395 real images for selection | Original 2,077 real test images |
| Real-only | 1,708 real images | 395 usable original real validation images | Fixed 500-image real holdout |
| Sequential | Selected 10,000 synthetic images, then the same 1,708 real training images | Synthetic validation in the synthetic stage; the same 395 real validation images in real adaptation | Same 500-image holdout as real-only |

The real-only holdout uses seed-42 multilabel stratification of the original real train/test pool, preserving original validation membership and excluding validation index 34 under the recorded duplicate-exclusion protocol. The sequential study reuses the saved real split. The synthetic subset approximately preserves the original label/chart distribution after exact deduplication and table separation. Exact membership lives in the external protocol artifacts; matching counts or a seed alone is insufficient to reproduce membership.

The synthetic-only test population differs from the later studies. Real-only versus sequential is a paired test-population comparison, but class weighting differs too, so it is not an isolated causal estimate of pretraining.

## Training and selection

All studies use a pinned SigLIP-base-patch16-384 encoder and 13 logits: one binary logit plus twelve independent multilabel issue logits. Sigmoid produces scores. The objective combines binary BCE-with-logits and conditional category BCE on ground-truth misleading training images.

The original synthetic-only adaptation updates the last transformer block; the later studies update the last two blocks, normalization/pooling and heads. Recorded configurations specify batch sizes, accumulation, learning rates and weighting. Maximum epochs are 50 per stage, with early-stopping patience 20. The primary checkpoint is selected by validation binary macro-F1; separate category-macro-F1 checkpoints are reported where retained. Test metrics never select checkpoints or thresholds. Thresholds remain 0.5.

## Safe review and execution

The shared notebook revision was executed in a fresh server kernel: 103 cells, no cell error outputs, no training launched. This publication additionally checks notebook structure, Python syntax and embedded report consistency. This is not a fresh reproduction of training or a production inference validation.

An ordinary Run All keeps expensive launch recipes commented out and model-loading switches disabled. It reads saved artifacts and displays reports. Source appendices are inactive documentation. Imports must run again after a restart; training does not.

First-time reproduction additionally requires the external protocol/data artifacts, compatible environment, correct paths and an authorized backup connection. The notebook is an experiment record, not a one-click installation package. Reading reports takes seconds to minutes; cache preparation and encoder training can take hours on the P4. See the notebook runtime table before explicitly enabling work.

## Suggested review focus

Check split integrity and leakage, target/category order, domain-specific checkpoint selection, conditional-loss masking, weighting, cache precision consistency, checkpoint reconstruction, resumption state, and binary/conditional-category/whole-pipeline metric denominators. In particular, Hit@2-any is distinct from recovering both labels. The final category analysis is exploratory test-set analysis; it must not be used to tune thresholds or relabel test examples for better scores.
