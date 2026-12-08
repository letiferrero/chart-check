# chart_check.experiments

The complete experiment: nine models (CNN from scratch, EfficientNet-B0 and SigLIP, each
trained on A synthetic only, B real only, C synthetic → real), from the data to the website.
`notebooks/Chart_Check_complete.ipynb` only calls these modules and explains the results;
the same steps run from the command line.

| module | what it holds |
|---|---|
| `registry.py` | the nine models: bucket paths of checkpoints (with SHA-256), histories and predictions; `fetch()` downloads them anonymously from `gs://charts_models` into `~/.cache/chart_check_experiments` (`CHART_CHECK_CACHE`). |
| `protocol.py` | loads the shared protocol (`protocol/` at the repository root), runs its checks, reads the real images when downloaded (`raw_data/`, or `CHART_CHECK_DATA`). |
| `metrics.py` | the team's metrics (binary, conditional categories, pipeline, ranking), threshold 0.5. |
| `history.py` | the nine training histories with common column names. |
| `inference.py` | loads any of the nine checkpoints with its family's preprocessing and predicts. |
| `stats.py` | paired bootstrap and exact McNemar test. |
| `analysis.py` | the notebook's analyses (sections 2-14): checks, results, intervals, categories, paired tests, domain gap. |
| `website.py` | the three website models and the changes they led to (section 15): calibration, agreement, chart detector, truncated axes. |
| `drawn.py` | bar charts drawn twice, axis from zero and truncated (section 15.3). |
| `plots.py` | the notebook's figures. |
| `cnn.py` | CNN from scratch training (Diogo Borges's recipe). |
| `launch.py` | data download and re-training of each family with its recorded code, into `runs/` (`CHART_CHECK_RUNS`); never writes to the bucket. |
| `siglip_runner.py` | runs the recorded SigLIP scripts (`results/siglip_shared_protocol/recorded_source`) with local paths. |
| `__main__.py` | the command line below. |

## Command line

```bash
uv sync --all-groups
uv run python -m chart_check.experiments check                  # protocol, checkpoints, predictions
uv run python -m chart_check.experiments report --out reports/  # every table (CSV) and figure (PNG)
uv run python -m chart_check.experiments download               # real + synthetic data (Hugging Face access)
uv run python -m chart_check.experiments rerun                  # the nine checkpoints again (needs the data)
uv run python -m chart_check.experiments train cnn --regimes B  # re-train into runs/ (data + GPU)
```

## The notebook

The notebook is written by `scripts/build_notebook.py` (its cells are kept there as text, so
changes are reviewed as Python, not JSON). After changing a module or a cell:

```bash
uv run python scripts/build_notebook.py
uv run --with nbconvert jupyter nbconvert --execute --to notebook --inplace notebooks/Chart_Check_complete.ipynb
```

Tests: `uv run pytest -q tests/test_experiments.py` (no network).
