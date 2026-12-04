"""Write notebooks/05_training_workbench.ipynb, the thin driver of the training package.

The notebook only calls the package (``chart_check.training``): all logic
lives in ``src/``, so the notebook stays short and its outputs are the only
thing that changes between runs. Rebuild it after editing the cells here::

    python scripts/workbench/make_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "notebooks" / "05_training_workbench.ipynb"

CELLS: list[tuple[str, str]] = [
    ("markdown", """# Chart Check: training on the Workbench GPU

This notebook drives the PyTorch training package (`src/chart_check/training`).
Every step is a function or command of the package; see `docs/training.md`.

Before the first run, in a Workbench terminal:

```bash
bash scripts/workbench/setup_env.sh      # PyTorch for this GPU + training libraries
bash scripts/workbench/sync_data.sh      # Arrow data from the bucket to data/arrow
```

Then pick the kernel **Chart Check (PyTorch GPU)**."""),
    ("markdown", "## 1. The machine\n\nWhich GPU, how much memory, which precision (bf16 needs an L4/A100)."),
    ("code", """import os
from pathlib import Path

# The notebook lives in notebooks/: work from the project folder.
if Path.cwd().name == "notebooks":
    os.chdir("..")

import pandas as pd
from chart_check.training.config import GpuProfile, MODEL_PRESETS

gpu = GpuProfile.detect()
print(gpu.describe())
for name, preset in MODEL_PRESETS.items():
    print(f"{name:16s} needs >= {preset.min_gpu_memory_gb:>4.0f} GB  -> {'ok' if gpu.memory_gb >= preset.min_gpu_memory_gb else 'too small'}")"""),
    ("markdown", "## 2. The data\n\nCounts of every split, label names, and the team id map (`real/test/125` -> misviz index)."),
    ("code", "!python -m chart_check.training check-data --data-root data/arrow"),
    ("markdown", """## 3. Leak check of the splits

Track 1 is the paper's split: its test charts share 10 near-duplicate groups
with the training charts (a known property of Misviz, reported, not changed).
Track 2 shares none."""),
    ("code", """!python -m chart_check.training audit --split track1
!python -m chart_check.training audit --split track2"""),
    ("markdown", """## 4. A smoke run first

A few charts, one epoch: checks the whole path (data, model, checkpoints,
metrics, export) in a minute or two before spending GPU hours."""),
    ("code", "!python -m chart_check.training train --model efficientnet_b0 --split track2 --recipe synth_then_real --smoke"),
    ("markdown", """## 5. The parity runs

The same settings as the team's earlier runs, to check the package
reproduces them before running anything new."""),
    ("code", """!python -m chart_check.training train --model efficientnet_b0 --split track2 --recipe real --seed 42
!python -m chart_check.training train --model siglip_base --split track2 --recipe real --seed 42"""),
    ("markdown", """## 6. A grid in the background

`run_grid.sh` keeps running when this tab closes. `--dry-run` lists the runs
and a rough upper bound of the time on this GPU."""),
    ("code", """!python -m chart_check.training grid --preset setups --models efficientnet_b0 siglip_base --dry-run
# !bash scripts/workbench/run_grid.sh start setups --models efficientnet_b0 siglip_base
# !bash scripts/workbench/run_grid.sh status setups"""),
    ("markdown", """## 7. Results

One row per finished run (test charts). `caught_at_10pct` = share of misleading
charts flagged when 10% of clean charts get a false warning; `hit_at_2` = one of
the two top issues is right."""),
    ("code", """from chart_check.training.compare import RunComparison

comparison = RunComparison("runs")
table = comparison.table()
table[["run", "test_charts", "caught_at_10pct", "hit_at_2", "binary_macro_f1", "roc_auc", "minutes"]]"""),
    ("markdown", """Does synthetic pre-training help? Paired by test chart, for every seed both
setups have; "better" only when every seed's 95% interval is above 0."""),
    ("code", """# result = comparison.compare_setups("siglip_base_track2_synth_then_real", "siglip_base_track2_real")
# result["verdict"]"""),
    ("markdown", "## 8. How far are synthetic charts from real ones?\n\nSee `src/chart_check/analysis/distribution.py` for the five measurements."),
    ("code", """!python -m chart_check.analysis.distribution --model siglip_base --n-real 1000 --n-synthetic 1000 --umap
import json
print(json.dumps(json.load(open("runs/_analysis/distribution/distribution.json"))["classifier_two_sample"], indent=1))"""),
    ("code", """from IPython.display import Image, display
display(Image("runs/_analysis/distribution/pca_2d.png", width=600))"""),
    ("markdown", """## 9. Export for the API

`export/<run>.pt` loads in the API as it is (EfficientNet state dict, or the
SigLIP tail file). Upload only when the team agrees on the model."""),
    ("code", """# !python -m chart_check.training export --run runs/siglip_base_track2_synth_then_real_s42
# !python -m chart_check.training export --run runs/siglip_base_track2_synth_then_real_s42 --upload gs://charts_models/<folder>/"""),
]


def build() -> dict:
    """The notebook as nbformat 4 JSON."""
    cells = []
    for number, (kind, source) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"cell-{number:02d}", "metadata": {},
                "source": source.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Chart Check (PyTorch GPU)", "language": "python",
                           "name": "chart-check-train"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    """Write the notebook (atomically)."""
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    partial = TARGET.with_suffix(".ipynb.part")
    partial.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    partial.replace(TARGET)
    print(f"Wrote {TARGET}")


if __name__ == "__main__":
    main()
