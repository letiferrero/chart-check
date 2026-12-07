"""Write the two Workbench notebooks of the training package.

- ``notebooks/05_training_workbench.ipynb``: the thin driver (command lines,
  grids in the background, the comparison table).
- ``notebooks/06_training_demo.ipynb``: a walk through one experiment with
  the Python API, step by step (data, settings, leak check, training, curves,
  metrics, scoring your own charts, comparing, export).
- ``notebooks/07_run_on_workbench.ipynb``: self-contained. Upload this one
  file to any Workbench VM, open it with any Python 3 kernel, Run All: it
  clones the branch, builds its own environment, copies the data, trains and
  shows the results. The kernel it runs in is never changed.

Both only call the package (``chart_check.training``): all logic lives in
``src/``, so the notebooks stay short and their outputs are the only thing
that changes between runs. Rebuild them after editing the cells here::

    python scripts/workbench/make_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT / "notebooks" / "05_training_workbench.ipynb"
DEMO = ROOT / "notebooks" / "06_training_demo.ipynb"
RUN = ROOT / "notebooks" / "07_run_on_workbench.ipynb"

DRIVER_CELLS: list[tuple[str, str]] = [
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


DEMO_CELLS: list[tuple[str, str]] = [
    ("markdown", """# Chart Check: one experiment, step by step

A demo of the training package from a Workbench notebook: everything below
is a call to `chart_check.training`, nothing is re-implemented here.

1. the machine and the data
2. one experiment's settings
3. the leak check of its split
4. training (resumable: run the cell again after a crash)
5. learning curves and test metrics
6. scoring your own charts with the trained model
7. comparing runs, exporting for the API

On a GPU it trains for real (EfficientNetB0 on track 2: about 10 minutes
on an L4). On a CPU the same cells run the *smoke* version (a few charts,
one epoch), so the notebook can be tried anywhere.

Before the first run, in a Workbench terminal:

```bash
bash scripts/workbench/setup_env.sh      # PyTorch for this GPU + training libraries
bash scripts/workbench/sync_data.sh      # Arrow data from the bucket to data/arrow
```

Then pick the kernel **Chart Check (PyTorch GPU)**."""),
    ("markdown", "## 1. The machine"),
    ("code", """import logging
import os
from pathlib import Path

# The notebook lives in notebooks/: work from the project folder.
if Path.cwd().name == "notebooks":
    os.chdir("..")

import json

import matplotlib.pyplot as plt
import pandas as pd

from chart_check.training.config import GpuProfile

# The package logs every step (epochs, scores, files written): show them here.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s", force=True)
for noisy in ("httpx", "urllib3", "datasets", "filelock", "PIL"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

gpu = GpuProfile.detect()
print(gpu.describe())"""),
    ("markdown", """## 2. The data

`data/arrow/` holds three Arrow folders: `real` (the 2,599 Misviz charts with
every split ready), `synth_13855` (our balanced synthetic sample) and
`synth_all` (all of Misviz-synth). `check()` counts every split and compares
with the expected counts."""),
    ("code", """from chart_check.training.data.sources import ArrowChartStore

store = ArrowChartStore("data/arrow")
report = store.check()
print("problems:", report["problems"] or "none")
pd.DataFrame(report["counts"]).fillna("").T"""),
    ("markdown", "A few test charts with their labels (`misleader` = the issues, empty when the chart is fine):"),
    ("code", """test_charts = store.real["track2_test"]
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, i in zip(axes, [0, 1, 2, 3]):
    chart = test_charts[i]
    ax.imshow(chart["image"])
    ax.set_title(f"{chart['key']}: " + (", ".join(chart["misleader"]) or "not misleading"), fontsize=9)
    ax.axis("off")
plt.show()"""),
    ("markdown", """## 3. One experiment's settings

An experiment = one model, one split, one recipe, one seed. Everything else
comes from the model's preset (`MODEL_PRESETS` in `config.py`) and can be
changed here (`epochs=`, `encoder_lr=`, `batch_size=`, ...).

`REFERENCE_PROTOCOL = True` trains as the Keras reference runs did (every
training chart, the final weights); `False` keeps a validation fold aside and
the epoch with the best validation score (see `docs/training.md`, *Results so far*)."""),
    ("code", """from chart_check.training.config import ExperimentConfig

MODEL = "efficientnet_b0"     # cnn | efficientnet_b0 | siglip_base | siglip_so400m (L4/A100 only)
SPLIT = "track2"              # track1 | track2 | curve_1026 | ... | team_official | team_1708
RECIPE = "real"               # real | synth_only | synth_then_real | mix
SEED = 42
REFERENCE_PROTOCOL = True
SMOKE = not gpu.is_gpu        # a CPU only runs the few-chart smoke version

config = ExperimentConfig(
    model=MODEL, split=SPLIT, recipe=RECIPE, seed=SEED, smoke=SMOKE,
    selection="last" if REFERENCE_PROTOCOL else "best",
    train_on_validation=REFERENCE_PROTOCOL,
)
print("run folder: runs/" + config.run_name)
pd.Series(vars(config.resolve(on_gpu=gpu.is_gpu)), name="resolved settings").to_frame()"""),
    ("markdown", """## 4. The leak check

What do the training, validation and test charts share? Chart keys must be 0.
Near-duplicate groups (the same chart posted twice) and websites shared with
the test charts make the test score too optimistic. Track 2 shares no group;
track 1 (the paper's split) shares 10. Every run saves this as `audit.json`."""),
    ("code", """from chart_check.training.data.splits import SplitAudit, SplitPlan

split = SplitPlan(SPLIT, config.validation_fold).resolve(store)
audit = SplitAudit({"train": split.train, "val": split.val, "test": split.test}).run()
print("verdict:", audit["verdict"], audit["problems"])
pd.DataFrame(audit["pairs"]).T[["shared_keys", "shared_groups", "shared_websites"]]"""),
    ("markdown", """## 5. Train

`Experiment(config).run()` does every step and writes `runs/<run_name>/`.
A finished run is skipped; an interrupted one resumes from its last epoch,
so this cell can simply be run again. For long jobs that must survive a
closed browser tab, use `scripts/workbench/run_grid.sh` (section 9)."""),
    ("code", """from chart_check.training.experiment import Experiment

run_dir = Experiment(config, gpu).run()
sorted(p.name for p in run_dir.iterdir())"""),
    ("markdown", "## 6. Learning curves\n\nOne row per epoch and stage (`stages/*/history.csv`)."),
    ("code", """history = pd.concat(pd.read_csv(path) for path in sorted(run_dir.glob("stages/*/history.csv")))
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 3.5))
history.plot(x="epoch", y=[c for c in history if c.startswith("train_") and "loss" in c], ax=left, marker="o")
left.set_title("training loss")
history.plot(x="epoch", y=["val_binary_macro_f1", "val_roc_auc"], ax=right, marker="o")
right.set_title("validation" + (" (these charts trained too)" if config.train_on_validation else ""))
plt.show()
history"""),
    ("markdown", """## 7. Test metrics

`metrics.json` has the team's own metrics (`team`) and ours (`ours`):
*caught at 10% false warnings* = share of misleading charts flagged when 10%
of clean charts get a warning; *Hit@2* = one of the two top-scored issues is
right. The intervals resample near-duplicate groups."""),
    ("code", """metrics = json.loads((run_dir / "metrics.json").read_text())
test = metrics["test"]
summary = {
    "test charts": test["ours"]["charts"],
    "caught at 10% false warnings": test["ours"]["caught_at_10pct_false_warnings"],
    "  95% interval": test["ours"].get("ci95", {}).get("caught_at_10pct_false_warnings"),
    "Hit@2": test["ours"]["hit_at_2"],
    "  95% interval ": test["ours"].get("ci95", {}).get("hit_at_2"),
    "binary macro-F1 at 0.5 (team)": test["team"]["binary"]["macro_f1"],
    "ROC-AUC (team)": test["team"]["binary"]["roc_auc"],
}
pd.Series(summary, name=config.run_name).to_frame()"""),
    ("markdown", """Every test chart's 13 probabilities are saved (`predictions_test.parquet`).
From them: the trade-off between charts caught and false warnings, and how
well each issue is ranked (average precision vs its chance level)."""),
    ("code", """from sklearn.metrics import average_precision_score, roc_curve

from chart_check.training.labels import TARGET_NAMES

predictions = pd.read_parquet(run_dir / "predictions_test.parquet")
false_warnings, caught, _ = roc_curve(predictions.y_is_misleading, predictions.p_is_misleading)

misleading = predictions[predictions.y_is_misleading == 1]
issues = []
for issue in TARGET_NAMES[1:]:
    y = misleading[f"y_{issue}"]
    if y.sum():
        issues.append({"issue": issue, "charts": int(y.sum()), "chance": y.mean(),
                       "average_precision": average_precision_score(y, misleading[f"p_{issue}"])})
issues = pd.DataFrame(issues).set_index("issue").sort_values("average_precision")

fig, (left, right) = plt.subplots(1, 2, figsize=(14, 4.5))
left.plot(false_warnings, caught)
left.axvline(0.10, color="grey", linestyle="--")
left.set_xlabel("false warnings (share of clean charts)")
left.set_ylabel("misleading charts caught")
issues[["chance", "average_precision"]].plot.barh(ax=right)
right.set_title("issues, on truly misleading test charts")
plt.tight_layout()
plt.show()"""),
    ("markdown", """## 8. Score your own charts

`ChartPredictor` loads the run's weights and prepares each picture exactly as
in training (white background, padded to a square). It takes PIL pictures or
file paths: put your own PNG/JPG files in a list."""),
    ("code", """from chart_check.training.predict import ChartPredictor

predictor = ChartPredictor.from_run(run_dir)
print(predictor.describe())

pictures = [test_charts[i]["image"] for i in range(4)]
names = [test_charts[i]["key"] for i in range(4)]
# Or your own files: predictor.predict(["my_chart.png", "screenshot.jpg"])
scores = predictor.predict(pictures, names=names)
scores["true_issues"] = [", ".join(test_charts[i]["misleader"]) for i in range(4)]
scores[["p_misleading", "warning", "top_issue_1", "top_issue_2", "true_issues"]]"""),
    ("markdown", """## 9. More runs, and comparing them

Long jobs belong in the background: `run_grid.sh` keeps going when the tab
closes, skips finished runs and resumes the interrupted one. `--dry-run` lists
the runs with a rough upper bound of their time on this GPU."""),
    ("code", """!python -m chart_check.training grid --preset reference --dry-run
# !bash scripts/workbench/run_grid.sh start reference
# !bash scripts/workbench/run_grid.sh status reference"""),
    ("code", """from chart_check.training.compare import RunComparison

comparison = RunComparison("runs")
comparison.table()[["run", "test_charts", "caught_at_10pct", "hit_at_2", "binary_macro_f1", "roc_auc", "minutes"]]"""),
    ("markdown", """Two setups, chart by chart on the same test charts, for every seed both
have. "better" only when every seed's 95% interval is above 0:"""),
    ("code", """# result = comparison.compare_setups("efficientnet_b0_track2_synth_then_real", "efficientnet_b0_track2_real")
# result["verdict"]"""),
    ("markdown", """## 10. Export for the API

`export/<run>.pt` is the file for the API, with the preprocessing and checkpoint
rule of the run (EfficientNet: `chart-check-efficientnet-dual-v2`, served by
`TorchChartModel`; SigLIP base: `chart-check-siglip-tail-v2`, see
docs/training.md). Upload only when the team agrees on the model."""),
    ("code", """from chart_check.training.export import Exporter

if not SMOKE:
    print(Exporter(run_dir).export())
# !python -m chart_check.training export --run {run_dir} --upload gs://charts_models/<folder>/"""),
]


RUN_CELLS: list[tuple[str, str]] = [
    ("markdown", """# Chart Check: train and test from scratch on Workbench

**Upload only this file** to the Workbench JupyterLab, open it with any
Python 3 kernel and choose *Run > Run All Cells*. It:

1. clones the repository's training branch into its own folder (`~/chart-check-run`);
2. builds a separate PyTorch environment there (`scripts/workbench/setup_env.sh`):
   **the kernel this notebook runs in, and every other environment, stay untouched**;
3. copies the real charts from the bucket (~350 MB);
4. trains the networks in `MODELS` one after another (default: EfficientNetB0,
   the small CNN and SigLIP base; track 2, the Keras reference protocol);
5. shows them side by side, next to the numbers reported in the pull request.

On a GPU the runs are real. On an RTX A5000 EfficientNetB0 took 1 minute and
SigLIP base 5; on a Tesla P4 expect a few minutes for EfficientNetB0 and the
CNN and up to about an hour for SigLIP base (estimates: never measured on a
P4), plus ~15 minutes of setup the first time. Without a GPU it runs the
few-chart *smoke* version, which only proves the setup works.

The trained networks stay in `~/chart-check-run/runs/<run>/`. To remove
everything afterwards: `rm -rf ~/chart-check-run` and
`jupyter kernelspec uninstall chart-check-train`."""),
    ("markdown", "## Settings"),
    ("code", """import json
import os
import subprocess
from pathlib import Path

REPO = "https://github.com/letiferrero/chart-check.git"
BRANCH = os.environ.get("CHART_CHECK_BRANCH", "feat/training-package")
WORKDIR = Path(os.environ.get("CHART_CHECK_WORKDIR", Path.home() / "chart-check-run"))

# Trained one after another. siglip_so400m needs an L4 or larger (not a P4).
MODELS = ["efficientnet_b0", "cnn", "siglip_base"]
SPLIT, RECIPE, SEED = "track2", "real", 42
REFERENCE_PROTOCOL = True     # every training chart, final weights (as the Keras runs)

VENV_PYTHON = WORKDIR / ".venv" / "bin" / "python"


def sh(command: str, cwd: Path = WORKDIR) -> str:
    # Show the output live; stop the notebook if the command fails.
    process = subprocess.Popen(["bash", "-c", command], cwd=cwd, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               env=dict(os.environ, PYTHONUNBUFFERED="1"))
    lines = []
    for line in process.stdout:
        print(line, end="")
        lines.append(line)
    if process.wait() != 0:
        raise RuntimeError(f"Command failed (exit {process.returncode}): {command}")
    return "".join(lines)"""),
    ("markdown", "## 1. The code\n\nA fresh clone the first time; afterwards the branch is updated to its latest commit."),
    ("code", """if (WORKDIR / ".git").exists():
    sh(f"git fetch --quiet origin {BRANCH} && git checkout --quiet -B {BRANCH} origin/{BRANCH}")
else:
    sh(f"git clone --quiet --branch {BRANCH} {REPO} {WORKDIR}", cwd=Path.home())
sh("git log --oneline -1")"""),
    ("markdown", """## 2. Its own PyTorch environment

`setup_env.sh` picks the PyTorch build for this GPU (Tesla P4: torch 2.6.0
for CUDA 12.4), installs it in `~/chart-check-run/.venv` and registers the
kernel *Chart Check (PyTorch GPU)* for the other notebooks. Skipped when the
environment is already there (5-10 minutes the first time)."""),
    ("code", """ready = VENV_PYTHON.exists() and subprocess.run(
    [VENV_PYTHON, "-c", "import torch, chart_check.training"], capture_output=True).returncode == 0
if ready:
    print("Environment already built:", VENV_PYTHON)
else:
    sh("bash scripts/workbench/setup_env.sh")"""),
    ("markdown", "## 3. The data\n\nThe real charts from `gs://charts_project/data-chart-check/arrow/real`, then a count check."),
    ("code", """sh("source .venv/bin/activate && bash scripts/workbench/sync_data.sh --real")"""),
    ("markdown", "## 4. Train\n\nThe package's own command line, run with the new environment, one model after another. The whole log is shown here and kept in `runs/<run>/train.log`. A finished run is skipped, an interrupted one resumes: running the notebook again never repeats work."),
    ("code", """ON_GPU = subprocess.run([VENV_PYTHON, "-c", "import torch; print(torch.cuda.is_available())"],
                        capture_output=True, text=True, check=True).stdout.strip() == "True"
print("GPU:", ON_GPU)
if not ON_GPU:
    print("No GPU: smoke runs (a few charts, one epoch). Their scores mean nothing.")

run_dirs = {}
for model in MODELS:
    flags = f"--model {model} --split {SPLIT} --recipe {RECIPE} --seed {SEED}"
    if REFERENCE_PROTOCOL:
        flags += " --selection last --train-on-validation"
    if not ON_GPU:
        flags += " --smoke"
    print(f"\\n===== {model} =====")
    log = sh(f"{VENV_PYTHON} -m chart_check.training train {flags}")
    # The command prints the run folder as its last line.
    run_dirs[model] = WORKDIR / log.strip().splitlines()[-1].strip()
run_dirs"""),
    ("markdown", "## 5. Results\n\nRead from each run's files (`metrics.json`, `history.csv`): plain pandas and matplotlib, any kernel. One row per model, all on the same test charts."),
    ("code", """import matplotlib.pyplot as plt
import pandas as pd

metrics = {model: json.loads((run_dir / "metrics.json").read_text()) for model, run_dir in run_dirs.items()}
pd.DataFrame({model: {
    "test charts": m["test"]["ours"]["charts"],
    "caught at 10% false warnings": m["test"]["ours"]["caught_at_10pct_false_warnings"],
    "Hit@2": m["test"]["ours"]["hit_at_2"],
    "binary macro-F1 at 0.5 (team metric)": m["test"]["team"]["binary"]["macro_f1"],
    "ROC-AUC (team metric)": m["test"]["team"]["binary"]["roc_auc"],
    "minutes": round(m["seconds"] / 60, 1),
} for model, m in metrics.items()}).T.round(3)"""),
    ("code", """fig, (left, right) = plt.subplots(1, 2, figsize=(12, 3.5))
for model, run_dir in run_dirs.items():
    history = pd.read_csv(run_dir / "history.csv")
    left.plot(history["epoch"], history["train_loss"], marker="o", label=model)
    right.plot(history["epoch"], history["val_binary_macro_f1"], marker="o", label=model)
left.set_title("training loss")
right.set_title("validation binary macro-F1" + (" (these charts trained too)" if REFERENCE_PROTOCOL else ""))
left.legend()
right.legend()
plt.show()"""),
    ("markdown", "How well each issue is ranked on the truly misleading test charts (average precision per model; chance = how common the issue is):"),
    ("code", """first = next(iter(metrics.values()))["test"]["ours"]["per_issue_average_precision"]
per_issue = pd.DataFrame({
    model: {issue: row["average_precision"] for issue, row in m["test"]["ours"]["per_issue_average_precision"].items()}
    for model, m in metrics.items()
})
per_issue["chance"] = pd.Series({issue: row["chance"] for issue, row in first.items()})
per_issue.round(3)"""),
    ("markdown", """## 6. Same numbers as the pull request?

The pull request's GPU runs (RTX A5000 / RTX 4090, torch 2.14) against this
machine. Expect a point or two of difference (another GPU, another torch,
non-deterministic GPU kernels); a big gap means something is wrong. An empty
cell = no reported number yet: this machine's run is the first one."""),
    ("code", """REPORTED = {  # track 2, real only, reference protocol, seed 42 (docs/training.md)
    "efficientnet_b0": {"caught": 0.728, "hit_at_2": 0.791},
    "siglip_so400m": {"caught": 0.918, "hit_at_2": 0.874},
}
same_setup = REFERENCE_PROTOCOL and SPLIT == "track2" and RECIPE == "real" and SEED == 42
if not ON_GPU:
    print("Smoke runs: nothing to compare, the setup works.")
else:
    reported = {model: REPORTED.get(model, {}) if same_setup else {} for model in metrics}
    print(pd.DataFrame({model: {
        "caught, this machine": m["test"]["ours"]["caught_at_10pct_false_warnings"],
        "caught, pull request": reported[model].get("caught"),
        "Hit@2, this machine": m["test"]["ours"]["hit_at_2"],
        "Hit@2, pull request": reported[model].get("hit_at_2"),
    } for model, m in metrics.items()}).T.round(3).to_string())"""),
    ("markdown", "## 7. The trained networks\n\n`best.pt` is the trained model; `export/<run>.pt` is the same network for the API, with its preprocessing and checkpoint rule (docs/training.md, *Export for the API*). Nothing is uploaded."),
    ("code", """for run_dir in run_dirs.values():
    for path in sorted([run_dir / "best.pt", *(run_dir / "export").glob("*.pt")]):
        print(f"{path.stat().st_size / 1e6:7.1f} MB  {path}")
print()
print("Next: open notebooks/06_training_demo.ipynb in", WORKDIR, "with the kernel 'Chart Check (PyTorch GPU)'")
print("Upload, only when the team agrees:")
print(f"  {VENV_PYTHON} -m chart_check.training export --run <run folder> --upload gs://charts_models/<folder>/")"""),
]


def build(cells: list[tuple[str, str]], kernel: dict[str, str] | None = None) -> dict:
    """The notebook as nbformat 4 JSON."""
    built = []
    for number, (kind, source) in enumerate(cells):
        cell = {"cell_type": kind, "id": f"cell-{number:02d}", "metadata": {},
                "source": source.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        built.append(cell)
    return {
        "cells": built,
        "metadata": {
            "kernelspec": kernel or {"display_name": "Chart Check (PyTorch GPU)", "language": "python",
                                     "name": "chart-check-train"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write(target: Path, cells: list[tuple[str, str]], kernel: dict[str, str] | None = None) -> None:
    """Write one notebook (atomically)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".ipynb.part")
    partial.write_text(json.dumps(build(cells, kernel), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    partial.replace(target)
    print(f"Wrote {target}")


def main() -> None:
    """Write the three notebooks."""
    write(DRIVER, DRIVER_CELLS)
    write(DEMO, DEMO_CELLS)
    # Any Python 3 kernel: this notebook builds the training environment itself.
    write(RUN, RUN_CELLS, {"display_name": "Python 3", "language": "python", "name": "python3"})


if __name__ == "__main__":
    main()
