# Chart Check

Detect potentially misleading design choices in chart images.

This is a multi-label image-classification project covering twelve
design-issue categories. A chart may have no annotated issue, one issue,
or several issues together.

The project analyses visual design, not the factual accuracy of the
underlying data or the author's intent.

## Project status

Data exploration and shared preprocessing are in progress.
The team will compare a CNN trained from scratch with transfer learning
and partial fine-tuning.

## Environment setup

Python 3.12 and uv are required.

From the repository root:

```bash
uv sync
```

In VS Code, select the Python interpreter from the project's `.venv`.

## Datasets

- **Misviz:** 2,604 annotated real-chart records, downloaded from
  [Hugging Face](https://huggingface.co/datasets/UKPLab/misviz).
- **Misviz-synth:** 57,665 synthetic charts, downloaded from
  [TUdatalib](https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/5003).

Original labels and split assignments are preserved.

For real Hugging Face data, `train` corresponds to the original small
development partition: 131 records. The remaining partitions are
`validation` with 396 records and `test` with 2,077 records.

## Download real data

First obtain access to the dataset through its Hugging Face page.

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

The script reuses existing local data or downloads and saves the dataset
under `raw_data/real/hf_dataset/`. It checks partition record counts;
image integrity is audited separately.

## Download synthetic data

```bash
uv run scripts/download_synthetic.py
```

The script reuses existing image files. For a fresh setup, it downloads
and verifies the archive parts, then extracts the synthetic images.

Allow approximately 22 GiB of free space during fresh extraction.
If interrupted, rerun the command to resume where supported.

Synthetic metadata and images are stored under `raw_data/synthetic/`.

## Exploration

Open:

```text
notebooks/01_data_exploration_letizia.ipynb
```

Select the project kernel and execute cells from top to bottom.

The notebook reads local data; it does not automatically download them.
Real test images and labels are excluded from exploratory analysis and
model selection. Technical integrity and overlap checks are separate.

## Repository conventions

- Code, comments and documentation are written in English.
- Raw datasets remain unchanged.
- `raw_data/`, `data/` and `models/` are ignored by Git.
- Cloning the repository does not download datasets or model weights.
- Work on task branches and merge through reviewed pull requests.
- Shared preprocessing functions will live in `src/chart_check/`.
