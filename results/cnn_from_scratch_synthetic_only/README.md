# CNN from Scratch — Synthetic Only

Version 1 of the Chart Check CNN experiments.

## Purpose

Evaluate the original synthetic-training checkpoint
of the sequential CNN on the common real test set.

No new training was performed.

## Artifact structure

- checkpoints/: Original selected synthetic checkpoint.
- historical_training/: Original training records.
- provenance/: Historical protocol and provenance.
- model/: Architecture and model identity.
- protocol/: Frozen evaluation protocol and evaluator.
- held_out_test/: Official Version 1 predictions and metrics.
- prediction_caches/: Official predictions for all versions.
- comparison/: Three-version comparison and statistics.
- figures/: Publication-ready PNG and PDF figures.
- report/: Final scientific report and comparison tables.
- config.json: Consolidated experiment configuration.
- artifact_inventory.csv: Artifact sizes and SHA-256 hashes.
- final_experiment_summary.json: Machine-readable summary.

## Evaluation

All three versions use identical real test images,
ground-truth targets and category order.

All classification thresholds are fixed at 0.5.

The primary metric is binary macro F1.

## Reproducibility

The checkpoint and prediction caches are verified
using SHA-256 fingerprints.

Saved predictions are sufficient to reproduce the
reported numerical evaluation without model inference.

The original model checkpoint is required only
to reproduce inference.

Large checkpoint files and bootstrap arrays should
remain in the shared experiment storage rather than Git.
