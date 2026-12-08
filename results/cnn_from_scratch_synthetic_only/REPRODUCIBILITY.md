# Reproducibility and Artifact Availability

This directory contains the lightweight scientific artifacts
for Version 1 (Synthetic Only) and the comparison of all
three CNN experiments.

## Model provenance

Version 1 restores the original synthetic-stage checkpoint
selected at epoch 46 during the approved sequential experiment.

No additional training, real-data adaptation, checkpoint
reselection or threshold optimization was performed.

## Complete artifact archive

The complete archive is available in the shared project
Google Drive:

diogo/cnn-from-scratch-synthetic-only/backup/

Archive:
chart_check_cnn_from_scratch_synthetic_only_FINAL.zip

SHA-256:
0bf98b4cfef633a763b951df31b5cb8b0105f4eb8bb5deb07ac9d2cafe5c7324

The original artifact inventory describes the complete archive,
not only the subset published in this repository.

Large checkpoints, binary prediction caches, bootstrap arrays
and full JSONL manifests are preserved in the complete archive.

## Notebook

The original notebook is archived in the bucket:
gs://charts_models/cnn_from_scratch/shared_protocol/A_synthetic_only/notebooks/CNN_from_scratch_Synthetic_Only.ipynb

The team's results for all models are in notebooks/Chart_Check_complete.ipynb.

The default execution loads and verifies the saved archive
and displays the existing experimental results.

No retraining or additional model inference is required.

The safe-default execution was independently tested using
the original archive, with zero execution errors.

## Common evaluation

All three CNN versions were evaluated using the same 500
real test images, ordered image IDs, ground-truth targets,
category order and preprocessed image tensors.

The classification threshold was fixed at 0.5.

All reported comparisons were computed from saved predictions.
