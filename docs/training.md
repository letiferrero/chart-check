# Training with PyTorch on a Workbench GPU

`src/chart_check/training` trains, compares and exports chart classifiers
from the Arrow chart data. One command line, one folder per run, every run
resumable. This page explains how to use it and what it does.

## The idea in one picture

```
data/arrow/            config (model, split, recipe, seed)
  real/                         |
  synth_13855/   --->  Experiment(config).run()
  synth_all/                    |
                                v
runs/<run_name>/   config.json  audit.json  stages/1_synthetic/ 2_real/
                   best.pt  last.pt  history.csv  train.log
                   predictions_val.parquet  predictions_test.parquet
                   metrics.json  export/<run_name>.pt  COMPLETE.json
```

- **Model**: `cnn` (small, from scratch), `efficientnet_b0` (ImageNet),
  `siglip_base` (`google/siglip-base-patch16-384`), `siglip_so400m`
  (`google/siglip-so400m-patch14-384`). Both SigLIP revisions are pinned.
- **Split**: which real charts train, validate and test (table below).
- **Recipe**: `real`, `synth_only`, `synth_then_real` (synthetic stage,
  then real stage from its best weights), `mix` (real + `--mix-ratio`
  synthetic charts per real chart, one stage).
- **Seed**: run every setup with at least two seeds (42 and 7).

Every model has two heads: one says *misleading or not*, the other scores
the 12 issues (order of `ISSUE_LABELS`). The issue loss only counts on
truly misleading charts (as in the team's runs).

## On the Workbench VM

**Quickest check, no setup:** upload `notebooks/07_run_on_workbench.ipynb`
alone to the VM's JupyterLab, open it with any Python 3 kernel and *Run All*.
It clones this branch into `~/chart-check-run`, runs the two scripts below
there (its own `.venv`; the kernel it runs in is never changed), copies only
the real charts (`sync_data.sh --real`, ~350 MB), trains EfficientNetB0, the
small CNN and SigLIP base one after another (track 2, reference protocol;
edit `MODELS` to change the list) and shows them side by side, next to the
numbers below. Without a GPU it runs the smoke version (setup check only).

By hand:

```bash
bash scripts/workbench/setup_env.sh       # PyTorch for this GPU + training libraries
source .venv/bin/activate
bash scripts/workbench/sync_data.sh       # gs://charts_project/data-chart-check/arrow -> data/arrow
```

`setup_env.sh` does not use `uv sync`: the lock file brings TensorFlow and
the CPU build of PyTorch. It installs the CUDA build that matches the GPU
(Tesla P4: torch 2.6.0 for CUDA 12.4, the last builds with P4 support;
newer GPUs: current torch for CUDA 12.8), then the package and its
training libraries, and registers the Jupyter kernel
*Chart Check (PyTorch GPU)* for `notebooks/05_training_workbench.ipynb`
(the commands) and `notebooks/06_training_demo.ipynb` (one experiment step
by step with the Python API; on a CPU it runs the smoke version).

Which GPU for which model:

| GPU (memory)      | cnn | efficientnet_b0 | siglip_base | siglip_so400m |
|-------------------|-----|-----------------|-------------|---------------|
| P4 (8 GB)         | yes | yes             | yes, fp32, slow | no        |
| T4 (16 GB)        | yes | yes             | yes, fp32   | no            |
| L4 (24 GB), A100  | yes | yes             | yes, bf16   | yes, bf16     |

The run refuses to start when the GPU is too small and says which machine
to pick (`g2-standard-8` = one L4). On a P4 the package turns cuDNN off,
as the team's SigLIP notebook does there.

## First commands

```bash
python -m chart_check.training check-data          # counts, label names, team id map
python -m chart_check.training audit --split track2
python -m chart_check.training train --model efficientnet_b0 --split track2 --recipe real --smoke
```

A smoke run takes a few charts and one epoch: it tests the whole path
(data, model, checkpoints, metrics, export) in a minute or two. A CPU only
accepts smoke runs.

The parity runs (do these first on the GPU: they should land near the
team's earlier numbers):

```bash
python -m chart_check.training train --model efficientnet_b0 --split track2 --recipe real --seed 42
python -m chart_check.training train --model siglip_base     --split track2 --recipe real --seed 42
python -m chart_check.training train --model siglip_so400m   --split track2 --recipe real --seed 42   # L4/A100 only
```

Every model setting has a preset (`MODEL_PRESETS` in `config.py`); any of
them can be changed on the command line (`--epochs`, `--encoder-lr`,
`--batch-size`, `--trainable-blocks`, ...). A changed setting gets its own
run folder (a short hash is added to the name), so results are never
overwritten. `--config runs/<run>/config.json` re-runs a saved setup.

Input files count by their **contents**, not their paths: the team's split
CSV (`--team-split-csv`) and a synthetic manifest (`manifest:<file>`, with
`--synthetic-metadata`) are hashed, and the name gets a `d<6 hex>` part.
Another file, or the same file with other charts, gets another folder.
Each run folder also keeps `data_identity.json`: the ordered charts and
labels of every part (real train / val / test, synthetic train / val).
Before a finished run is skipped or an interrupted one resumes, the data is
read again and must match; otherwise the run stops with an error instead
of reusing results that belong to other data. A folder made before this
file existed is refused too (delete it or use `--name`).

## Grids

```bash
python -m chart_check.training grid --preset setups --models efficientnet_b0 siglip_base --dry-run
bash scripts/workbench/run_grid.sh start setups --models efficientnet_b0 siglip_base
bash scripts/workbench/run_grid.sh status setups
```

| preset          | runs                                                                                   |
|-----------------|----------------------------------------------------------------------------------------|
| `setups`        | every model x real / synth_only / synth_then_real x track 1 / track 2 x seeds 42, 7     |
| `curve`         | efficientnet_b0, siglip_base x real / synth_then_real x curve_1026 / 1526 / 2077        |
| `mix`           | efficientnet_b0, siglip_base x mix 0.25 / 1 / 4 on track 2                              |
| `team_protocol` | siglip_base on the team's split with their 10k synthetic manifest (`--team-manifest`)  |
| `model_size`    | siglip_base vs siglip_so400m on track 2                                                |
| `reference`     | efficientnet_b0, siglip_base, siglip_so400m on track 2, real only, Keras protocol (parity) |
| `smoke`         | every code path on a few charts                                                        |

`--dry-run` prints each run with a rough upper bound of its time on this
GPU. `run_grid.sh` keeps going when the browser tab closes; after a crash
or a VM restart, `start` again: finished runs are skipped and the
interrupted one resumes from its last epoch.

## Splits

| split           | training charts                    | validation             | test                         |
|-----------------|------------------------------------|------------------------|------------------------------|
| `track1`        | 526 (Misviz dev + val)             | grouped fold 0 (105)   | 2,073 (Misviz test)          |
| `track2`        | 2,077 (526 + 1,551 moved from test)| grouped fold 0 (416)   | 522                          |
| `curve_1026`    | 526 + 500                          | grouped fold 0         | 510 (`curve_test`)           |
| `curve_1526`    | 526 + 1,000                        | grouped fold 0         | 510                          |
| `curve_2077`    | track 2's 2,077                    | grouped fold 0         | 510                          |
| `team_official` | Misviz dev (131)                   | Misviz val minus `real/validation/34` (394) | 2,073       |
| `team_1708`     | the team's 1,708 (`--team-split-csv`) | the team's 395      | the team's 500               |

Validation is always taken from the training charts (near-duplicates stay
in one fold). The test charts are only used for the final score.

`audit` (and every run's `audit.json`) counts what two parts share:
chart keys (must be 0), near-duplicate groups and websites. Track 1 is
the paper's split and shares 10 near-duplicate groups between training
and test charts (7 with training, 3 with validation); track 2 and the
curve splits share none. `team_official` shares 9.

## What is measured

`metrics.json` has, for the validation and the test charts:

- `team`: the team's own `evaluate` (binary, issues on true misleading
  charts, whole pipeline), re-implemented and checked against their
  recorded `metrics.py` (see `tests/test_training_evaluate.py`);
- `ours`: `caught_at_10pct_false_warnings` (share of misleading charts
  flagged when at most 10% of clean charts get a warning), `hit_at_1`,
  `hit_at_2` (one of the 2 top-scored issues is right), average precision
  per issue next to its chance level, and 95% intervals that resample
  near-duplicate groups;
- `at_validation_thresholds`: test scores with thresholds chosen on the
  validation charts only.

The best epoch is chosen on validation binary macro-F1 at threshold 0.5,
as in the team's runs (`--selection best`, the default). The supervisor's
Keras reference used another protocol: all training charts, every epoch at a
constant learning rate, the final weights kept. Run it with
`--selection last --train-on-validation` (validation scores are then only
logged: those charts trained too). Predictions are saved per chart
(`predictions_*.parquet`: ids, 13 targets `y_*`, 13 probabilities `p_*`).

## Results so far (parity with the Keras reference)

Track 2, real charts only, the 522 test charts. Measured on 24 GB GPUs
(RTX A5000 / RTX 4090, torch 2.14.1 + CUDA 12.6) from this branch.

With the reference protocol (`--selection last --train-on-validation`,
`grid --preset reference`), the PyTorch package lands on the Keras numbers:

| model                   | caught at 10% false warnings, Keras → PyTorch | Hit@2, Keras → PyTorch |
|-------------------------|-----------------------------------------------|------------------------|
| efficientnet_b0, seed 42 | 73.1% → 72.8%                                | 77.2% → 79.1%          |
| efficientnet_b0, seed 7  | 75.5% → 78.6%                                | 78.6% → 79.4%          |
| siglip_so400m, seed 42   | 92.9% → 91.8%                                | 83.8% → 87.4%          |

Every gap is within the difference between two seeds.

With the default protocol (validation fold 0 held out, best epoch on
validation macro-F1 at 0.5), seed 42:

| model           | caught at 10% false warnings | Hit@2 |
|-----------------|------------------------------|-------|
| efficientnet_b0 | 69.5%                        | 72.3% |
| siglip_base     | 88.7%                        | 83.8% |
| siglip_so400m   | 87.9%                        | 79.1% |

The default protocol scores 3–5 points lower for two reasons: about 400
fewer training charts, and a noisy choice of epoch (macro-F1 at a fixed
0.5 threshold on 416 charts; for so400m it kept epoch 1 of 4). For final
numbers, use the reference protocol with settings fixed in advance; use
the default one to compare settings, never to report a test score that was
also used to pick them. SigLIP base vs so400m under the reference protocol
is not measured yet (`grid --preset reference --models siglip_base`).

## Scoring charts from a notebook

```python
from chart_check.training.predict import ChartPredictor

predictor = ChartPredictor.from_run("runs/efficientnet_b0_track2_real_trainval_s42")
predictor.predict(["my_chart.png", "screenshot.jpg"])   # or PIL pictures
```

One row per chart: the misleading probability, the warning, the two
top-scored issues and the 12 issue probabilities. Pictures are prepared as
in training (white background, padded to a square). The warning uses the
validation threshold for 10% false warnings; runs trained on their
validation charts use 0.5.

## Comparing runs

```bash
python -m chart_check.training compare                       # one row per finished run
python -m chart_check.training compare --a siglip_base_track2_synth_then_real --b siglip_base_track2_real
python -m chart_check.training ensemble --runs runA runB --name siglip_base_track2_ens
```

`--a/--b` compares two setups chart by chart on the same test charts:
300 resamples of near-duplicate groups, the same for both runs. The
verdict says "better" only when every shared seed's 95% interval is above
0, "worse" when every one is below, otherwise "no clear difference".
Smoke runs never count, and two runs of one seed are refused. Test charts
are always scored on the original labels, also when `--label-version v2|v3`
trains on curated ones, so two runs are always compared on the same truth.

## Real vs synthetic charts

```bash
python -m chart_check.analysis.distribution --model siglip_base --n-real 1000 --n-synthetic 1000 --umap
```

Both sets go through the same frozen network; the module docstring
explains the five measurements (PCA, classifier AUC, MMD, KS per
component, nearest neighbours). Results land in `runs/_analysis/distribution/`.

## Export for the API

Every finished run writes `export/<run_name>.pt` (+ `.sha256`). Each file
records how the run was trained, which a server must reproduce:
`preprocessing = "pad_to_white_square"` (the training charts are white
squares, padded and never stretched), `image_size`, `selection`
(`binary_macro_f1` = best validation epoch, `last_epoch` = final weights,
as in the reference protocol) and `trained_on_validation`.

- `efficientnet_b0`: format `chart-check-efficientnet-dual-v2`, the weights
  under `weights`. The API's `TorchChartModel` checks the metadata, loads
  the weights with `strict=True` and pads uploads to a white square before
  the 224 px resize. The models already deployed are bare state dicts:
  they keep their stretched preprocessing. An older API cannot load a v2
  file (it has no `model_state_dict` key), so it never stretches one.
- `siglip_base`: format `chart-check-siglip-tail-v2`, the tensors of the
  `chart-check-siglip-tail-v1` file (last two blocks + heads, loadable by
  the API's `make_tail`) plus the metadata. The v1 server
  (`chart_check.api.siglip`, SigLIP deployment branch) stretches uploads
  and accepts only `binary_macro_f1`, so it refuses v2 files. Serving one
  needs a v2 loader: pad to a white square before the SigLIP processor,
  and accept the recorded `selection`;
- `siglip_so400m`: the same layout; the API serves SigLIP base only;
- `cnn`: weights + metadata (no API loader yet).

`python -m chart_check.training export --run runs/<run> --upload gs://charts_models/<folder>/`
uploads only when `--upload` is given.

## The team's chart ids

The team names real charts `real/<split>/<row>` (the row inside the
Hugging Face `UKPLab/misviz` split). `TeamIdMap` turns them into our
`misviz_index`: row `i` of split `train` / `validation` / `test` is the
`i`-th chart of Misviz `dev` / `val` / `test` in `misviz.json` order.
Checked with the identical pair the team removed (`real/validation/34` =
misviz 231 and `real/test/147` = misviz 181: same content hash in the
file names) and four test charts the team showed (same pictures, same
labels). `check-data --misviz-json misviz.json` re-checks the whole order.

Facts that matter for the team's protocol:

- `real/validation/34` (misviz 231) **is** in the Arrow data; the split
  modes drop it from validation as the team does.
- Five Misviz charts are not in the Arrow data (their download failed):
  misviz 1335 (validation) and 1360, 2010, 2124, 2536 (test). The team
  split therefore has 394 of its 395 validation charts here; the test
  charts of `team_1708` that are missing are listed in the run's log.
- `team_1708` needs the team's `team_real_split.csv`; it is not in the
  repository yet. Committing it (e.g. `protocol/team_real_split.csv`)
  would make that split reproducible for everyone.

## Reproducibility

- Seeds: Python, NumPy, PyTorch and the data loader order are seeded and
  saved in `last.pt`; a resumed run continues with the same random state
  (on a CPU it gives bit-identical weights, see the tests). On a GPU some
  cuDNN kernels are not deterministic: expect small differences between
  two runs of the same seed, which is one more reason to use two seeds.
- SigLIP's frozen blocks are computed once per chart and cached on disk
  (`runs/_cache/prefix/`, float16 like the API), so later epochs only run
  the trained blocks. Synthetic training charts are augmented (JPEG,
  brightness, contrast, rescaling) and are not cached.

## Tests

```bash
uv sync --group train --group analysis
uv run pytest -q tests/test_training_*.py
```

They build a 40-chart Arrow folder in a temporary directory and run on a
CPU in about two minutes.
