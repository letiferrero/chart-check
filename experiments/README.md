# experiments/

Support code and data protocol for `notebooks/Chart_Check_complete.ipynb`, the
project's single notebook (nine models: CNN from scratch, EfficientNet-B0 and
SigLIP, each trained on A synthetic only, B real only, C synthetic → real).

| path | what it holds |
|---|---|
| `protocol/` | the shared protocol packages (Letizia Ferrero): real split and labels, the 10k synthetic training selection, the synthetic validation list. IDs and labels only, no images. |
| `chart_check_experiments/registry.py` | the nine models: bucket paths of checkpoints (with SHA-256), histories and predictions; `fetch()` downloads them anonymously from `gs://charts_models` into `~/.cache/chart_check_experiments` (`CHART_CHECK_CACHE`). |
| `chart_check_experiments/protocol.py` | loads the protocol, runs its checks, reads the real images when downloaded (`raw_data/`, or `CHART_CHECK_DATA`). |
| `chart_check_experiments/metrics.py` | the team's metrics (binary, conditional categories, pipeline, ranking), threshold 0.5. |
| `chart_check_experiments/history.py` | the nine training histories with common column names. |
| `chart_check_experiments/inference.py` | loads any of the nine checkpoints with its family's preprocessing and predicts. |
| `chart_check_experiments/stats.py` | paired bootstrap and exact McNemar test. |
| `chart_check_experiments/plots.py` | the notebook's figures. |
| `chart_check_experiments/cnn.py` | CNN from scratch training (Diogo Borges's recipe). |
| `chart_check_experiments/launch.py` | data download and re-training of each family with its recorded code, into `runs/` (`CHART_CHECK_RUNS`); never writes to the bucket. |
| `chart_check_experiments/siglip_runner.py` | runs the recorded SigLIP scripts (`notebooks/siglip_review/recorded_source`) with local paths. |
| `build_notebook.py` | writes the notebook from the cells it holds as text. |

Rebuild and run the notebook:

```bash
uv sync --all-groups
uv run python experiments/build_notebook.py
uv run --with nbconvert jupyter nbconvert --execute --to notebook --inplace notebooks/Chart_Check_complete.ipynb
```

Tests: `uv run pytest -q tests/test_experiments.py` (no network).
