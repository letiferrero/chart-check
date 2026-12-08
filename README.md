# Chart Check

Detect potentially misleading design choices in chart images.

The first baseline predicts whether a chart has at least one annotated
misleading design issue. All twelve issue categories are retained for
later multi-label classification experiments.

A chart may have no annotated issue, one issue or several issues.
The project analyses visual design, not the factual accuracy of the
underlying data or the author's intent.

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

## Environment setup

Python 3.12 and uv are required.

From the repository root, run:

```bash
uv sync
```

In VS Code, select the Python interpreter and notebook kernel from
the project's `.venv`.

## Datasets

- **Misviz:** 2,604 annotated real-chart records, downloaded from
  [Hugging Face](https://huggingface.co/datasets/UKPLab/misviz).
- **Misviz-synth:** 57,665 synthetic charts, downloaded from
  [TUdatalib](https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/5003).

Raw datasets remain unchanged. Original labels and split assignments
are preserved, with one exclusion applied only to the working real
validation partition.

### Original synthetic partitions

| Partition | Records |
|---|---:|
| `train` | 46,164 |
| `train_small` | 5,522 |
| `dev` | 1,778 |
| `val` | 1,858 |
| `test` | 2,343 |

These are separate author-defined partitions. Do not assume that
`train_small` is contained within `train`.

### Original real partitions

| Hugging Face name | Original partition | Records |
|---|---|---:|
| `train` | `dev` | 131 |
| `validation` | `val` | 396 |
| `test` | `test` | 2,077 |

The real Hugging Face `train` partition is the original small development
set. It is not equivalent to the large synthetic training partition.

## Download real data

First request and obtain access through the
[Hugging Face dataset page](https://huggingface.co/datasets/UKPLab/misviz).

If you have not authenticated locally, run:

```bash
uv run python -c "from huggingface_hub import login; login(add_to_git_credential=False)"
```

Enter your personal read token privately when prompted.
Never put tokens in source code, notebooks, Git or Slack.

Then run:

```bash
uv run scripts/download_real.py
```

The script reuses the existing saved dataset or downloads it from
Hugging Face and saves it under `raw_data/real/hf_dataset/`.

It checks original partition counts. Image integrity is audited separately.

## Download synthetic data

Run:

```bash
uv run scripts/download_synthetic.py
```

The script reuses existing image files. For a fresh setup, it downloads
and verifies the archive parts, then extracts the synthetic images.

Allow approximately 22 GiB of free space during fresh extraction.
If interrupted, rerun the command to resume where supported.

Metadata and images are stored under `raw_data/synthetic/`.
Source URLs and checksums are recorded in `scripts/data_sources.json`.

Both download scripts have successfully reused existing local data.
Fresh remote downloads have not been retested with the simplified scripts.

## Local data structure

```text
raw_data/
├── synthetic/
│   ├── misviz_synth.json
│   └── png/
├── real/
│   └── hf_dataset/
├── archives/
└── reports/
```

Synthetic image paths in the metadata are relative to
`raw_data/synthetic/`.

The real dataset is saved in Hugging Face's on-disk format and contains
an `image` column.

Cloning the repository does not download datasets.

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

Exploratory analysis uses synthetic training and real development data.
Real test images and labels are excluded from exploratory analysis
and model selection to prevent test-set leakage.

Technical image-integrity and exact-duplicate checks include all
partitions without analysing test labels.

The original data-loading cells remain separate from the working-data
loader so that original partition counts can still be inspected.

## Shared preprocessing

Reusable functions are stored in:

- `src/chart_check/data.py`: load local data and apply the working
  real validation exclusion.
- `src/chart_check/preprocessing.py`: encode targets and prepare images.

These functions can be imported by local notebooks and Colab training
code after installing the project in the relevant environment.
The Colab integration still needs to be checked by the model owners.

### Load working data

Run from the repository root after dataset setup:

```python
from pathlib import Path
from chart_check.data import load_data

# On Colab, replace this with the location of your data directory.
DATA_ROOT = Path("raw_data")
synthetic, real = load_data(DATA_ROOT)
```

The loader does not download data or modify raw files.
Synthetic metadata retain their original split assignments.

Working real partitions are:

| Hugging Face name | Meaning | Working records |
|---|---|---:|
| `train` | Original real development partition | 131 |
| `validation` | Validation with one duplicate excluded | 395 |
| `test` | Original real test partition | 2,077 |

### Validation duplicate exclusion

The image audit found identical rendered pixels at original real
validation index 34 and test index 147.

The loader excludes only validation index 34 from the working data.
The original validation files and the complete test partition remain
unchanged.

This exclusion refers to the dataset ordering audited in the notebook.
The loader checks original split sizes, but cannot detect a reordered
release with the same counts.

The added `original_index` column preserves original row positions.
Identify real images using both the split name and `original_index`.
After filtering, an original index may differ from a positional index
in the working dataset.

Both model pipelines must use the same validation exclusion.

### Encode classification targets

```python
from chart_check.preprocessing import ISSUE_LABELS, encode_targets

# Use image paths as identifiers for synthetic training targets.
training = synthetic.query("split == 'train'").set_index("image_path")
targets = encode_targets(training["misleader"])

# First baseline: one binary target.
binary_targets = targets["is_misleading"]

# Later multi-label experiments: twelve category targets.
category_targets = targets[ISSUE_LABELS]
```

The encoder returns twelve multi-hot category columns in the fixed
`ISSUE_LABELS` order, followed by `is_misleading`.

- An empty issue list produces thirteen zeros.
- One or more issues produce ones in the corresponding category columns
  and `is_misleading = 1`.
- Unknown category names raise an error.
- Input pandas Series indices are preserved.

An empty issue list means no issue was annotated; it does not guarantee
that the chart or its underlying data are correct.

The fixed category order is:

1. `3d`
2. `discretized continuous variable`
3. `dual axis`
4. `inappropriate axis range`
5. `inappropriate item order`
6. `inappropriate use of line chart`
7. `inappropriate use of pie chart`
8. `inconsistent binning size`
9. `inconsistent tick intervals`
10. `inverted axis`
11. `misrepresentation`
12. `truncated axis`

Use `ISSUE_LABELS` from the shared module rather than defining a
different category order in model code.

For real development targets:

```python
annotations = (
    real["train"]
    .select_columns(["original_index", "misleader"])
    .to_pandas()
    .set_index("original_index")["misleader"]
)
real_development_targets = encode_targets(annotations)
```

Targets and identifiers are not model input features.
Always select and shuffle images and their corresponding targets together.

### Prepare images

```python
from PIL import Image
from chart_check.preprocessing import prepare_image

image_path = DATA_ROOT / "synthetic" / training.index[0]

with Image.open(image_path) as image:
    prepared = prepare_image(image, size=(224, 224))
```

The function:

- Composites transparency onto a white background.
- Converts to RGB.
- Resizes while preserving proportions.
- Adds white padding without cropping.
- Returns a PIL RGB image with pixel values in the 0–255 range.
- Leaves the original file unchanged.

The default size is 224 × 224. It remains configurable and has not been
established as the optimal size.

Visual comparisons showed that larger inputs can retain more text
detail, but they also require more memory and computation.
Choose the size using validation performance and available resources.
Use the selected size consistently during training, evaluation and
inference.

Images can be prepared as batches are loaded. There is no requirement
to save a second processed copy of every image.

### Model-specific preprocessing

Scaling and model-specific normalisation belong in the model pipeline.
Follow the selected architecture's requirements and apply the required
transformation exactly once.

Apply augmentation or resampling only to training data.
Choose augmentations carefully: flips, rotations or crops may change
chart meaning or remove important axis information.

No categories are dropped and no automatic class balancing is applied
by the shared preprocessing functions.

## Checks performed

The notebook checks passed for:

- Empty, single-label and multi-label target encoding.
- Rejection of unknown categories.
- Preservation of target row indices.
- Agreement with the binary indicators calculated during exploration.
- Transparency handling and RGB conversion.
- Configurable image dimensions and white padding.
- Working dataset counts and original-index preservation.
- Target-identifier alignment in synthetic training and real
  development and validation data.

The full image audit decoded all 60,269 original images without errors.

It found 1,579 groups of identical rendered images, including one
group spanning real validation and test. These are group counts,
not counts of individual duplicated images.

No exact training-to-held-out image overlap was detected by this audit.
No conflicting category labels or binary targets were found among
identical images in the inspected synthetic training and real
development partitions.

Exact-pixel checks do not detect all near-duplicates, resized copies
or cropped versions. These checks do not establish model performance
or guarantee that small text remains readable after resizing.

Integration with the Colab training pipelines remains to be checked.

## Chart gate

An optional first step in the API answers "is this image a chart?" before
a model classifies it, so photos, documents, tables and text are turned
away with "This doesn't look like a chart" instead of getting issue scores.
It is a small logistic-regression head on the frozen embedding of the same
pinned SigLIP base the SigLIP classifier uses; with that classifier, both
share the frozen prefix, so the gate adds about a sixth of a SigLIP pass.

- Off by default. Turn it on with `CHART_GATE_PATH` (a local `gate.npz`, a
  `gs://` address or an `https://` link).
- Train it with `uv sync --group gate` and
  `uv run --group gate python -m chart_check.gate all --out data/gate`
  (build → embed → fit → evaluate; `--device cuda` on a GPU).
- Data: real Misviz charts from the classifier's **training** split only,
  Misviz-synth charts; ImageNet photos (gated: accept the terms on Hugging
  Face and log in; Imagenette is the automatic fallback), RVL-CDIP documents
  without chart classes, Misviz-synth data tables drawn as tables, text pages.
- The threshold is set on validation for at most 1 % rejected real charts.

Details, licences, the threshold rule and limitations: `docs/gate.md`.

## Training on Workbench

`src/chart_check/training` is a PyTorch training package for the Arrow
chart data: CNN, EfficientNet-B0, SigLIP base and SigLIP so400m; real,
synthetic, synthetic-then-real and mixed recipes; every split (tracks,
learning curve, the team's split); resumable runs, paired comparisons
and exports the API loads. Full guide: [docs/training.md](docs/training.md).

On a Vertex AI Workbench GPU VM:

```bash
bash scripts/workbench/setup_env.sh      # CUDA PyTorch for this GPU (no TensorFlow)
source .venv/bin/activate
bash scripts/workbench/sync_data.sh      # Arrow data from the bucket to data/arrow
python -m chart_check.training train --model efficientnet_b0 --split track2 --recipe real --smoke
python -m chart_check.training train --model siglip_base --split track2 --recipe real --seed 42
bash scripts/workbench/run_grid.sh start setups --models efficientnet_b0 siglip_base
python -m chart_check.training compare
```

Results go to `runs/<run_name>/` (kept out of Git by a `.gitignore`
inside `runs/`). The earlier notebooks driving these commands
(`notebooks/05`–`07`) were removed in favour of the complete notebook; they
remain in the Git history. Locally, `uv sync --group train --group analysis` and
`uv run pytest -q tests/test_training_*.py` run the tests on a CPU.

Two data facts for the team's protocol: `real/validation/34`
(misviz 231) is in the Arrow data and is dropped from validation as in
the team's runs; misviz 1335 (validation) and four test charts are not in
the Arrow data. Versioned EfficientNet exports record their white-square padding, which
the API reproduces. Historical weights keep their existing preprocessing;
incompatible SigLIP exports are refused (see docs/training.md).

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
- Run them locally with `uv sync --all-groups && uv run pytest -q` and
  `node --test frontend/tests/*.test.cjs`.
