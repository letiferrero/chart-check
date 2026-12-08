# Chart Check

Detect potentially misleading design choices in chart images.

Each model gives a binary "misleading" decision and scores for twelve
issue categories (truncated axis, dual axis, 3D, …). A chart may have no
annotated issue, one issue or several issues. The project analyses visual
design, not the factual accuracy of the underlying data or the author's
intent.

## Project status

The website is live: <https://chart-check-frontend-427936234454.europe-west1.run.app>.
An upload is checked for clarity (in the browser), then for being a chart
(an EfficientNet-B0 chart detector), and only then analyzed by the model
chosen in the menu. Every model below is trained on the team's shared real
split (1,708 train, 395 validation, 500 test images) and reports a binary
"misleading" decision plus 12 category scores.

| Model on the site | What it is | Real test (500 images) | Details |
|---|---|---|---|
| Vision-language model (SigLIP), **default** | SigLIP base, 10k synthetic then real | accuracy 0.886, binary macro-F1 0.867, ROC-AUC 0.949 | [docs/siglip_deployment.md](docs/siglip_deployment.md) |
| Vision model (EfficientNet) | EfficientNet-B0 (ImageNet), 10k synthetic then real | accuracy 0.818, binary macro-F1 0.785, ROC-AUC 0.881 | [docs/efficientnet_deployment.md](docs/efficientnet_deployment.md) |
| Basic model (CNN) | CNN trained from scratch, real data only | accuracy 0.794, binary macro-F1 0.756, ROC-AUC 0.853 | [docs/cnn_deployment.md](docs/cnn_deployment.md) |

The scores shown are temperature-scaled, with the temperature fitted on the
real validation charts only: no decision changes. Category scores are
experimental and conditional on a misleading chart: see
[docs/siglip_score_interpretation.md](docs/siglip_score_interpretation.md).
On request the site also runs a rule-based truncated-axis check
([docs/axis_check.md](docs/axis_check.md)). All nine models trained by the
team, and how these three were chosen, are in
`notebooks/Chart_Check_complete.ipynb`.

Run the whole site locally with `docker compose up --build`
(website on <http://localhost:8080>); deploy it with `scripts/deploy.sh`
([docs/deployment.md](docs/deployment.md)).

## Quick start

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required.

```bash
uv sync --all-groups                     # environment from uv.lock
uv run pytest -q                         # Python tests
node --test frontend/tests/*.test.cjs    # website tests
docker compose up --build                # the whole site on http://localhost:8080
```

In VS Code, select the interpreter and notebook kernel from the project's `.venv`.

## The complete notebook

`notebooks/Chart_Check_complete.ipynb` is the project's single notebook: the
shared data protocol and its checks, the three preprocessings, the nine
models (CNN from scratch, EfficientNet-B0 and SigLIP, each trained on
synthetic only, real only, and synthetic then real), their training curves,
test metrics, the 12 categories, paired statistical tests and the
calibration of the website's models.

```bash
uv sync --all-groups
uv run --with jupyter jupyter lab notebooks/Chart_Check_complete.ipynb
```

By default *Run All* retrieves the trained checkpoints, histories and
predictions from the public bucket (SHA-256 checked) and recomputes every
number and figure, with no GPU and no dataset. Switches in its first cell
download the data, re-run the checkpoints on the test charts, or re-train
any family with its recorded code (into `runs/`). All the code is in the
package `src/chart_check/experiments/` (see its `README.md`): the notebook
only calls it, and `python -m chart_check.experiments report` writes every
table and figure without the notebook. The notebook is rebuilt with
`python scripts/build_notebook.py`.

## Documentation

| topic | where |
|---|---|
| datasets, download, local layout, shared preprocessing | [docs/data.md](docs/data.md) |
| the nine experiments' code and CLI | [src/chart_check/experiments/README.md](src/chart_check/experiments/README.md) |
| training package for Vertex AI Workbench | [docs/training.md](docs/training.md) |
| API contract | [docs/api_contract.md](docs/api_contract.md) |
| deployment (Cloud Run) | [docs/deployment.md](docs/deployment.md) |
| the three website models | [SigLIP](docs/siglip_deployment.md), [EfficientNet](docs/efficientnet_deployment.md), [CNN](docs/cnn_deployment.md) |
| how to read the scores | [docs/siglip_score_interpretation.md](docs/siglip_score_interpretation.md) |
| rule-based truncated-axis check | [docs/axis_check.md](docs/axis_check.md) |
| optional SigLIP chart gate | [docs/gate.md](docs/gate.md) |
| model bucket (`gs://charts_models`) | [docs/models_bucket.md](docs/models_bucket.md) |

## Repository layout

| path | what it holds |
|---|---|
| `src/chart_check/api/` | the website's backend (FastAPI): models, chart detector, axis check |
| `src/chart_check/experiments/` | the complete experiment (nine models): analyses, website checks, figures, re-training; `python -m chart_check.experiments` |
| `src/chart_check/training/` | PyTorch training package for Workbench; `python -m chart_check.training` |
| `src/chart_check/gate/` | training of the chart gate; `python -m chart_check.gate` |
| `src/chart_check/analysis/` | real vs synthetic distribution analysis |
| `notebooks/Chart_Check_complete.ipynb` | the project's only notebook: calls `chart_check.experiments` and explains the results |
| `protocol/` | the shared protocol: real split, labels, 10k synthetic selection (IDs and labels only) |
| `results/` | recorded results and training code of each family (no weights: those are in `gs://charts_models`) |
| `scripts/` | data download, model export, deployment, notebook builder |
| `frontend/` | the website (static pages, nginx) |
| `docs/` | API contract, deployment, models, score interpretation, axis check |
| `tests/` | Python tests (`pytest`); `frontend/tests/` for the website |

## Data and licences

- **Misviz** (real charts, [Hugging Face](https://huggingface.co/datasets/UKPLab/misviz))
  and **Misviz-synth** (synthetic charts,
  [TUdatalib](https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/5003))
  are by UKPLab (TU Darmstadt). Check each dataset's page for its licence
  and cite their paper when using them. The datasets are not in this
  repository: download them as in [docs/data.md](docs/data.md).
- `protocol/` holds only image IDs, split assignments and labels.
- The chart gate's other data sources and their licences are in
  [docs/gate.md](docs/gate.md).

## Repository conventions

- Write code, comments and documentation in English.
- Keep raw datasets unchanged.
- Keep credentials out of source code and Git.
- `raw_data/`, `data/`, `models/` and `.venv/` are ignored by Git.
- Do not commit datasets or model weights.
- Keep reusable code in `src/chart_check/`; the notebook only calls it and
  explains the results (no long code cells).
- Commit dependency changes together with `uv.lock`.
- Work on task branches and merge through reviewed pull requests; the
  tests run on every pull request (`.github/workflows/tests.yml`).
- Run them locally with `uvx ruff@0.17.6 check .`, `uv sync --all-groups && uv run pytest -q` and
  `node --test frontend/tests/*.test.cjs`.
