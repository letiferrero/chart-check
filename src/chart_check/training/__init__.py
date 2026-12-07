"""PyTorch training package for Chart Check.

One experiment = one model trained with one recipe on one split, with one seed.
Everything an experiment produces is written to ``runs/<run_name>/``:

    config.json            the settings (and the values taken from the model preset)
    audit.json             leak check: websites and near-duplicate groups shared by the splits
    history.csv            one row per epoch (loss, validation scores, learning rates)
    best.pt / last.pt      best checkpoint (validation binary macro-F1) / resumable checkpoint
    metrics.json           validation and test metrics
    predictions_val.parquet, predictions_test.parquet
    export/                weights in the format the API loads

Typical use (see ``docs/training.md``)::

    python -m chart_check.training check-data --data-root data/arrow
    python -m chart_check.training train --model efficientnet_b0 --split track2 --recipe real
    python -m chart_check.training compare

The modules, in the order an experiment uses them:

- ``config``: ``ExperimentConfig``, ``MODEL_PRESETS``, ``GpuProfile``
- ``labels``: ``TargetEncoder`` (13 targets: is_misleading + 12 issues)
- ``data``: Arrow store, splits, recipes, transforms, PyTorch datasets
- ``models``: CNN, EfficientNetB0, SigLIP (base and so400m)
- ``losses``, ``trainer``, ``evaluate``: training loop and metrics
- ``experiment``, ``grid``: one run, many runs
- ``compare``, ``export``: tables, paired bootstrap, ensembles, API weights
"""

from __future__ import annotations
