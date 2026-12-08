"""Write notebooks/Chart_Check_complete.ipynb (the cells are kept here as plain text).

    python experiments/build_notebook.py
then run it (e.g. `uv run --with nbconvert jupyter nbconvert --execute --to notebook --inplace ...`).
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO / "notebooks" / "Chart_Check_complete.ipynb"

CELLS: list[tuple[str, str]] = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


# =====================================================================================
md(r"""
# Chart Check: the complete experiment

**Can a model tell whether a chart is misleading, and why?** This notebook takes the
three model families the team trained, under three training regimes each, from the data to
the results shown in the presentation and on the website.

| | A · synthetic only | B · real only | C · synthetic → real |
|---|---|---|---|
| **CNN from scratch** (Diogo Borges) | CNN A | CNN B (on the website) | CNN C |
| **EfficientNet-B0**, ImageNet (José Maria Larrosa, Jacopo Panza) | EfficientNet A | EfficientNet B | EfficientNet C (on the website) |
| **SigLIP Base**, image-text pretrained (Letizia Ferrero) | SigLIP A | SigLIP B | SigLIP C (on the website, default) |

Every model gives 13 outputs per chart: *is it misleading?* and, for each of 12
misleader categories (truncated axis, 3D, dual axis, …), *is this one present?*
All nine were trained and selected on the **same images** (the shared protocol, by
Letizia Ferrero) and tested once on the same **500 real charts**.

### How to run it

```bash
uv sync --all-groups                         # the project's locked environment
uv run --with jupyter jupyter lab notebooks/Chart_Check_complete.ipynb
```

**By default, "Run all" re-trains nothing.** Training the nine models took several GPU-days,
so, as is usual for a published experiment, the notebook *retrieves* what the training
produced instead: checkpoints, training histories and test predictions, from the team's
public bucket `gs://charts_models` (no Google account needed), each checked against its
recorded SHA-256. It then recomputes every metric and figure from those files. This mode
needs no GPU and no dataset (about 1 GB of downloads, a few minutes).

The switches in the next cell turn on the heavier parts:

| switch | what it does | needs |
|---|---|---|
| `DOWNLOAD_DATA` | downloads the real (Hugging Face, gated) and synthetic (TU Darmstadt, ~5 GB) data into `raw_data/` | HF access to `UKPLab/misviz`, ~25 GB free |
| `RERUN_INFERENCE` | re-runs the nine checkpoints on real test charts and compares with the saved predictions | the real data |
| `RUN_CHART_DETECTOR` | runs the website's chart detector on the 500 real test charts (section 15.2) | the real data |
| `RUN_AXIS_CHECK` | runs the website's OCR axis check on drawn bar charts (section 15.3) | Tesseract |
| `TRAIN` | re-trains the chosen families with their recorded code, into `runs/` | the data; a CUDA GPU (hours per model) |

Re-training never overwrites the recorded results or the bucket.
""")

code(r"""
# ---- Settings ---------------------------------------------------------------------------
DOWNLOAD_DATA = False      # real + synthetic data into raw_data/
RERUN_INFERENCE = False    # re-run the 9 checkpoints on real test charts (needs the real data)
REINFERENCE_IMAGES = 500   # how many test charts to re-run (all 500 takes ~15 min on a CPU)
TRAIN = {                  # what to re-train (needs the data; a GPU in practice)
    "cnn": [],             # any of "A", "B", "C"
    "efficientnet": False, # True = C (which also gives A) and B
    "siglip": False,       # True = B, then C (which also gives A)
}
BOOTSTRAP_SAMPLES = 2000   # paired bootstrap resamples for the confidence intervals
RUN_CHART_DETECTOR = False # run the website's chart detector on the 500 test charts (needs the real data)
RUN_AXIS_CHECK = False     # run the website's OCR axis check on drawn charts (needs Tesseract)
FIGURES_DIR = None         # a folder name to also save every figure as PNG
""")

# =====================================================================================
md(r"""
## 1. Setup

The support code is in `experiments/chart_check_experiments/` (one module per task: the model
registry, the protocol, the metrics, the histories, inference, statistics, plots and the
training launchers). The notebook only calls it, so that every step can be read here and
tested on its own (`tests/test_experiments.py`).
""")

code(r"""
import os
import platform
import sys
from pathlib import Path

import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")   # TensorFlow: errors only
warnings.filterwarnings("ignore", message="IProgress not found")

# The repository root, wherever the notebook is started from.
REPO = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
for folder in [REPO / "experiments", REPO / "src"]:
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from chart_check_experiments import history as H
from chart_check_experiments import inference as I
from chart_check_experiments import launch as L
from chart_check_experiments import metrics as M
from chart_check_experiments import plots
from chart_check_experiments import protocol as P
from chart_check_experiments import registry as R
from chart_check_experiments import stats as S

np.random.seed(42)
plots.style()
pd.set_option("display.precision", 3, "display.width", 160, "display.max_columns", 30)


def show(figure, name):
    if FIGURES_DIR:
        Path(FIGURES_DIR).mkdir(parents=True, exist_ok=True)
        figure.savefig(Path(FIGURES_DIR) / f"{name}.png", bbox_inches="tight")
    plt.show()


def short(path):
    return str(path).replace(str(Path.home()), "~")


print("Python", platform.python_version(), "| numpy", np.__version__, "| pandas", pd.__version__)
print("repository:", short(REPO))
print("downloads cached in:", short(R.CACHE))
print("data folder:", short(P.DATA), "| re-runs go to:", short(L.RUNS))
""")

# =====================================================================================
md(r"""
## 2. The data and the shared protocol

Two sources, both from the Misviz benchmark (Tonglet et al., 2025):

- **real charts** (`UKPLab/misviz` on Hugging Face): 2,604 charts collected from the web, labelled
  by hand. The team re-split them once, stratified on the 12 categories: **1,708 train /
  395 validation / 500 test**. One image (`real/validation/34`) was excluded.
- **synthetic charts** (Misviz-synth): 57,665 charts generated from data tables with known
  misleaders. Training uses a fixed **10,000-image selection** of the original training split
  (exact duplicates removed, proportional to label set × chart type, spread across data
  tables) and the original **1,858-image synthetic validation split**.

The protocol files (in `experiments/protocol/`) hold only IDs and labels. The checks below
prove that they are the agreed ones and that the splits are clean.
""")

code(r"""
LABELS = P.labels()
checks = P.checks()
display(checks)
assert checks.passed.all(), "a protocol check failed"
print("All", len(checks), "protocol checks passed.")
""")

code(r"""
summary = P.summary()
display(summary[["images", "misleading", "misleading %"]])
display(Markdown("**Images per category** (a chart can have several):"))
display(summary[LABELS].T)
""")

md(r"""
The category counts are small on the real side: five categories have fewer than 10 test
images. Per-category numbers below are therefore noisy, and the averages over categories
(macro-F1) weigh a 5-image category as much as `misrepresentation` (158 images).
""")

# =====================================================================================
md(r"""
## 3. Getting the data (only with `DOWNLOAD_DATA`)

- real: `scripts/download_real.py`. The dataset is gated: accept its terms on Hugging Face,
  then log in once with `hf auth login`.
- synthetic: `scripts/download_synthetic.py` downloads the official archive (~5 GB, checksums
  verified) and extracts only the images listed in the metadata.

Both scripts reuse what is already on disk.
""")

code(r"""
if DOWNLOAD_DATA:
    L.download_real()
    L.download_synthetic()
pd.Series({k: short(v) for k, v in L.data_status().items()})
""")

# =====================================================================================
md(r"""
## 4. Preprocessing

Each family kept the preprocessing its backbone expects. All three first paste the chart on
a **white background** (many charts are transparent PNGs, which would otherwise turn black)
and **never crop or stretch** it.

| family | resize | pixels given to the network |
|---|---|---|
| CNN from scratch | fit in 224×224 (TensorFlow, bilinear, antialiased), centred on white | 0…1 |
| EfficientNet-B0 | fit in 224×224 (Pillow, Lanczos), centred on white | 0…255 (the network normalises them itself) |
| SigLIP | the official SigLIP processor: 384×384 | −1…1 |

The same functions are used by the website (`src/chart_check/api/`). Below, one chart through
the three (a real training chart if the data is there, otherwise a small chart drawn here
with a transparent background).
""")

code(r"""
from PIL import Image

real_example = P.real_images("train")
if real_example is not None:
    example_id, example = next(real_example)
    caption = f"original: {example_id} ({example.size[0]}×{example.size[1]})"
else:
    figure, ax = plt.subplots(figsize=(6, 2.6))
    ax.bar(["2019", "2020", "2021", "2022"], [96, 97, 98.5, 99], color="#4c72b0")
    ax.set_ylim(95, 99.5)
    ax.set_title("A truncated axis")
    figure.patch.set_alpha(0)
    figure.canvas.draw()
    example = Image.fromarray(np.asarray(figure.canvas.buffer_rgba()))
    plt.close(figure)
    caption = f"original: drawn here, transparent ({example.size[0]}×{example.size[1]})"

from transformers import AutoImageProcessor

siglip_processor = AutoImageProcessor.from_pretrained(I.SIGLIP_ID, revision=I.SIGLIP_REVISION)
siglip_pixels = I.prepare_siglip(example, siglip_processor).permute(1, 2, 0).numpy()
cnn_pixels = I.prepare_cnn(example)
effnet_pixels = I.prepare_efficientnet(example)
for name, array in [("CNN", cnn_pixels), ("EfficientNet", effnet_pixels), ("SigLIP", siglip_pixels)]:
    print(f"{name:12s} shape {array.shape}, values {array.min():.2f} … {array.max():.2f}")

show(plots.preprocessing_examples({
    caption: np.asarray(example.convert("RGBA")),
    "CNN: 224×224, 0…1": cnn_pixels,
    "EfficientNet: 224×224, 0…255": effnet_pixels,
    "SigLIP: 384×384, −1…1 (shown rescaled)": (siglip_pixels + 1) / 2,
}, "One chart, three preprocessings"), "preprocessing")
""")

# =====================================================================================
md(r"""
## 5. The models and how they were trained

| | CNN from scratch | EfficientNet-B0 | SigLIP Base (patch 16, 384) |
|---|---|---|---|
| pretrained on | nothing (random init, seed 42) | ImageNet (1.3 M photos) | WebLI image-text pairs |
| parameters | 4.9 M, all trained | 4.07 M; fine-tuning trains blocks 6-7 + top conv (3.1 M) and the head | 93 M; fine-tuning trains the last 2 of 12 blocks, the pooling head and the 13 outputs (21 M) |
| framework | TensorFlow / Keras | TensorFlow / Keras | PyTorch |
| phases | one (C: synthetic, then real) | head warm-up on a frozen backbone, then fine-tuning; BatchNorm frozen throughout | head warm-up on a frozen backbone, then fine-tuning |
| optimiser | Adam, lr 1e-3 (C's real stage: 1e-4), batch 32 | Adam, warm-up lr 1e-3, fine-tuning lr 1e-5, batch 32 | AdamW (weight decay 1e-4): warm-up lr 1e-3, batch 64; fine-tuning lr 5e-6 (blocks) / 5e-5 (head), batch 8 × 4 accumulated, halved on plateau |
| epochs | ≤ 50, patience 20 | ≤ 50 per phase, patience 20 | ≤ 50 per phase, patience 20 |
| loss | BCE on *misleading* + BCE on the 12 categories, the latter only on truly misleading charts | same | same (B also up-weights rare categories: √(neg/pos), clipped to [1, 5]) |
| checkpoint selection | best **validation binary macro-F1** at threshold 0.5 | same | same |
| no augmentation, no class weights on the binary output, no oversampling | ✓ | ✓ | ✓ |

The category loss is computed only on misleading charts because a clean chart has no
category: the category head answers "*if* this chart is misleading, which misleaders?".
The website therefore shows categories only when the misleading score is ≥ 0.5.

**Selection is on validation only.** A models are selected on *synthetic* validation, B and C
on *real* validation. The test set was used once, after selection.

The CNN's architecture, read from its saved file:
""")

code(r"""
cnn_network = I.cnn_architecture(R.MODELS["cnn_A"].extra["architecture"])
cnn_network.summary(line_length=100)
assert cnn_network.count_params() == 4_884_077
""")

# =====================================================================================
md(r"""
## 6. Retrieving the nine trained models

For each model: the selected checkpoint (verified against the SHA-256 recorded at training
time), its training history and its predictions on the 500 real test charts (and on the 395
real validation charts, where they were saved). Then the checks that make the comparison
fair: same images, same order, same labels for every model, and labels equal to the protocol's.
""")

code(r"""
rows = []
for key, model in R.MODELS.items():
    path = R.fetch(model.checkpoint, model.checkpoint_sha256)     # raises if the hash differs
    rows.append({"model": model.label, "checkpoint": model.checkpoint.split("/")[-1],
                 "MB": round(path.stat().st_size / 2**20, 1), "selected epoch": model.selected_epoch,
                 "SHA-256": model.checkpoint_sha256[:16] + "…", "verified": True})
pd.DataFrame(rows).set_index("model")
""")

code(r"""
predictions = {key: I.saved_predictions(key) for key in R.MODELS}
validation = {key: I.saved_predictions(key, "validation") for key in R.MODELS}

test_frame = P.real_manifest().query("split == 'test'")
expected_targets = P.targets(test_frame)
reference = predictions["siglip_C"]
for key, p in predictions.items():
    assert p["probabilities"].shape == (500, 13), key
    assert np.isfinite(p["probabilities"]).all() and (p["probabilities"] >= 0).all() and (p["probabilities"] <= 1).all(), key
    assert list(p["image_ids"]) == list(reference["image_ids"]), f"{key}: different test images or order"
    assert np.array_equal(p["targets"], reference["targets"]), f"{key}: different labels"
order = {image_id: n for n, image_id in enumerate(test_frame.image_id)}
assert set(order) == set(reference["image_ids"])
assert np.array_equal(expected_targets[[order[i] for i in reference["image_ids"]]], reference["targets"])
TARGETS = reference["targets"]
print(f"All 9 prediction files: the same {len(TARGETS)} test charts in the same order, "
      f"labels equal to the protocol ({int(TARGETS[:, 0].sum())} misleading).")
print("Validation predictions available for:", [k for k, v in validation.items() if v is not None])
""")

# =====================================================================================
md(r"""
## 7. Re-running the checkpoints (only with `RERUN_INFERENCE`)

The strongest check that the saved predictions really come from the saved checkpoints: load
each one, preprocess the real test charts again, predict, and compare. Small differences
(≈1e-5) come from different hardware and library versions; the decisions at 0.5 must not change.
""")

code(r"""
if RERUN_INFERENCE:
    if P.real_dataset() is None:
        print("The real data is not in", P.REAL_DATA, "- set DOWNLOAD_DATA = True first.")
    else:
        import itertools
        pairs = list(itertools.islice(P.real_images("test"), REINFERENCE_IMAGES))
        ids, images = [p[0] for p in pairs], [p[1] for p in pairs]
        rerun = pd.DataFrame([I.compare(key, ids, images) for key in R.MODELS]).set_index("model")
        display(rerun)
        assert (rerun["same decisions (binary)"] == 1).all() and (rerun["max |difference|"] < 1e-3).all()
else:
    print("Skipped (RERUN_INFERENCE = False).")
""")

# =====================================================================================
md(r"""
## 8. Re-training (only with `TRAIN`)

Each family is re-trained with **its own recorded code**, unchanged, pointed at local paths:

- **CNN**: `chart_check_experiments/cnn.py`, Diogo Borges's recipe (architecture, loss,
  Adam, batch 32, ≤ 50 epochs, patience 20, best validation binary macro-F1).
  C re-uses A's best weights when A has been trained.
- **EfficientNet**: `results/efficientnet_b0_shared_protocol/code/effnet_aligned`, with a copy
  of its config pointing at `raw_data/` and the Cloud backup switched off.
- **SigLIP**: `notebooks/siglip_review/recorded_source` (Letizia Ferrero's scripts), through
  `chart_check_experiments/siglip_runner.py`, which only replaces their `/home/jupyter` paths.
  The scripts require a CUDA GPU.

Seeds are fixed, but GPU kernels are not bit-for-bit deterministic: expect numbers close to,
not identical with, the recorded ones. Everything goes to `runs/`. Afterwards, the new
checkpoints are run on the test set and compared with the recorded models.
""")

code(r"""
if TRAIN["cnn"]:
    for regime in TRAIN["cnn"]:
        L.train_cnn(regime)
if TRAIN["efficientnet"]:
    L.train_efficientnet()
if TRAIN["siglip"]:
    L.train_siglip()

retrained = L.new_checkpoints()
if retrained and P.real_dataset() is not None:
    rows = []
    for key, path in retrained.items():
        fresh = L.predict_test(key, path)
        for origin, p in [("recorded", predictions[key]), ("re-trained", fresh)]:
            rows.append({"model": R.MODELS[key].label, "run": origin,
                         **M.headline(M.evaluate(p["targets"], p["probabilities"]))})
    display(pd.DataFrame(rows).set_index(["model", "run"])[
        ["binary macro-F1", "ROC-AUC", "category macro-F1", "Hit@1"]])
else:
    print("No re-trained model in", short(L.RUNS), "(or no real data to test it on).")
""")

# =====================================================================================
md(r"""
## 9. Results on the 500 real test charts

All metrics use the fixed threshold 0.5 (never tuned):

- **binary**: misleading vs clean on all 500 charts. *Macro-F1* averages the F1 of the two
  classes, so a model that calls everything misleading (69 % of the test) scores only ≈ 0.41.
  ROC-AUC and PR-AUC measure the ranking, independent of the threshold.
- **categories**: the 12 categories on the 345 truly misleading charts (what the category head
  was trained for). *Macro-F1* = mean of the 12 per-category F1; *micro-F1* pools all decisions,
  so frequent categories dominate.
- **pipeline**: categories counted only when the binary score is ≥ 0.5, on all charts (what a
  user of the website sees).
- **ranking**: Hit@1 = the top-scored category is a true one; Hit@2 / Both@2 on the 46 charts
  with exactly two categories (one / both of them in the top two).

The whiskers are 95 % bootstrap intervals (resampling the 500 charts).
""")

code(r"""
RESULTS = {key: M.headline(M.evaluate(TARGETS, p["probabilities"])) for key, p in predictions.items()}
results = pd.DataFrame(RESULTS).T
results.index = [R.MODELS[k].label for k in results.index]
display(results)
""")

code(r"""
rng = np.random.default_rng(42)
samples = [rng.integers(0, len(TARGETS), len(TARGETS)) for _ in range(BOOTSTRAP_SAMPLES)]
INTERVALS = {}
for key, p in predictions.items():
    for metric, function in [("binary macro-F1", S.METRICS["binary macro-F1"]),
                             ("category macro-F1", S.METRICS["category macro-F1"]),
                             ("ROC-AUC", lambda t, q: M.roc_auc(t[:, 0], q[:, 0]))]:
        values = [function(TARGETS[i], p["probabilities"][i]) for i in samples]
        INTERVALS[(key, metric)] = tuple(np.percentile(values, [2.5, 97.5]))

show(plots.metric_bars(RESULTS, INTERVALS, ["binary macro-F1", "ROC-AUC", "category macro-F1"],
                       "Test results: three families × three training regimes"), "test_results")
""")

code(r"""
table = pd.DataFrame({R.MODELS[k].label: {
    m: f"{RESULTS[k][m]:.3f} [{INTERVALS[(k, m)][0]:.3f}, {INTERVALS[(k, m)][1]:.3f}]"
    for m in ["binary macro-F1", "ROC-AUC", "category macro-F1"]} for k in R.MODELS}).T
table
""")

md(r"""
**What the figure says**

- **Real data is what matters.** A (synthetic only) is weak for every family: binary macro-F1
  0.45-0.56, and EfficientNet A ranks charts no better than chance (ROC-AUC 0.49). B and C,
  which both see the 1,708 real training charts, are far better.
- **Synthetic pre-training helps a little, and not for every family.** C vs B: +0.025
  binary macro-F1 for EfficientNet, +0.005 for SigLIP, −0.06 for the CNN. Section 13 tests
  whether these differences are larger than sampling noise.
- **Pretraining matters more than the regime.** SigLIP B or C (≈ 0.87 binary macro-F1,
  ROC-AUC ≈ 0.95) beats every CNN and EfficientNet model; among the B and C models the CNN,
  which starts from nothing, is last.
- **Categories are hard for everyone.** The best category macro-F1 is 0.47 (SigLIP C). The CNN
  barely learns them (0.06): with 1,708 images and no pretraining it learns the frequent
  `misrepresentation` and little else (section 11).
""")

code(r"""
validation_results = pd.DataFrame({
    R.MODELS[k].label: M.headline(M.evaluate(v["targets"], v["probabilities"]))
    for k, v in validation.items() if v is not None}).T
display(Markdown("**Real validation** (395 charts; A models were *selected* on synthetic validation, "
                 "B and C on this split, so their numbers here are optimistic). Saved validation "
                 "predictions are not available for CNN A and C."))
validation_results[["binary macro-F1", "ROC-AUC", "category macro-F1", "Hit@1"]]
""")

# =====================================================================================
md(r"""
## 10. Learning curves

Validation metric after each epoch, all phases one after the other. Grey background =
validated on **synthetic** charts (A, and the first stage of C); white = validated on
**real** charts. The ring marks the checkpoint selected in each phase. A later phase starts
from the checkpoint selected in the previous one.
""")

code(r"""
HISTORIES = {key: H.history(key) for key in R.MODELS}
show(plots.learning_curves(HISTORIES, "val_binary_macro_f1", "binary macro-F1",
                           "Validation binary macro-F1 (the selection metric)"), "curves_binary")
""")

code(r"""
show(plots.learning_curves(HISTORIES, "val_category_macro_f1", "category macro-F1",
                           "Validation category macro-F1 (on misleading charts)"), "curves_categories")
""")

code(r"""
show(plots.learning_curves(HISTORIES, "train_loss", "training loss",
                           "Training loss (binary + conditional category BCE)"), "curves_loss")
""")

md(r"""
**Reading the curves**

- The **jump at the synthetic → real boundary** (C models) is the domain gap: a model at its
  best on synthetic validation starts low on real validation, then climbs within a few epochs.
- The **CNN B** curve is very unstable (0.28 → 0.77 → 0.40): with batch normalisation, a small
  dataset and a single validation pass per epoch, one epoch can flip many decisions. Its
  selected epoch (27) is partly luck, which is why the C-vs-B difference for the CNN should not
  be over-read.
- **SigLIP B** reaches 0.85 real validation macro-F1 within ten warm-up epochs with a frozen
  backbone: its pretrained features already separate misleading charts well.
- **EfficientNet B**'s fine-tuning phase never beat its warm-up, so its selected checkpoint is
  the warm-up one (epoch 46).
""")

# =====================================================================================
md(r"""
## 11. The 12 categories

F1 per category on the 345 truly misleading test charts (test support in brackets). A missing
bar is an F1 of 0.
""")

code(r"""
show(plots.category_f1(predictions, LABELS, "Per-category F1 on the misleading test charts"), "categories")
per_category = pd.DataFrame({
    R.MODELS[k].label: M.evaluate(TARGETS, p["probabilities"])["conditional"]["per_category"]["f1"]
    for k, p in predictions.items()}, index=LABELS)
per_category.insert(0, "test support", TARGETS[TARGETS[:, 0] == 1, 1:].sum(0).astype(int))
per_category
""")

md(r"""
- The categories with many examples and a **visible pattern** are learned best:
  `misrepresentation`, `3d`, `discretized continuous variable` (maps).
- The **axis** categories are weaker: `truncated axis` reaches at most 0.55, `inconsistent tick
  intervals` 0.43, and SigLIP never predicts `inverted axis` or `inappropriate axis range`
  correctly. They need reading the axis numbers, which these image models do not do (see the
  limits in section 16).
- Synthetic charts help some categories that are rare in the real training set (EfficientNet C
  vs B on `inappropriate axis range` and `inverted axis`), but with 5-6 test charts each this is
  anecdotal.
""")

code(r"""
ranking = pd.DataFrame({R.MODELS[k].label: M.evaluate(TARGETS, p["probabilities"])["ranking"]
                        for k, p in predictions.items()}).T
display(Markdown("**Ranking the categories** (independent of the 0.5 threshold): Hit@1 on the 345 "
                 "misleading charts; Hit@2 and Both@2 on the 46 charts with exactly two categories."))
ranking
""")

# =====================================================================================
md(r"""
## 12. The binary decision in detail
""")

code(r"""
show(plots.roc_pr(predictions), "roc_pr")
show(plots.confusion_matrices(predictions), "confusion")
""")

md(r"""
The A models sit near the diagonal of the ROC plot: trained on synthetic charts only, they do
not transfer to real ones (CNN A calls 84 % of the clean charts misleading). The B and C models
of each family have almost the same curves.
""")

# =====================================================================================
md(r"""
## 13. Are the differences real? Paired tests on the same 500 charts

Two tests for each pair of models, both *paired* (the two models are scored on the same charts,
which removes the variation due to which charts happen to be in the test set):

- **paired bootstrap** of the difference in macro-F1 (2,000 resamples): if the 95 % interval
  contains 0, the difference could be sampling noise;
- **exact McNemar test** on the binary decisions: among the charts where exactly one of the two
  models is right, is one right more often than a coin flip would give?

Several comparisons are made, so a single p-value just under 0.05 is weak evidence.
""")

code(r"""
PAIRS = [("cnn_B", "cnn_C"), ("efficientnet_B", "efficientnet_C"), ("siglip_B", "siglip_C"),
         ("cnn_A", "cnn_C"), ("efficientnet_A", "efficientnet_C"), ("siglip_A", "siglip_C"),
         ("efficientnet_C", "siglip_C"), ("cnn_C", "siglip_C"), ("cnn_C", "efficientnet_C"),
         ("cnn_B", "siglip_C"), ("cnn_B", "efficientnet_C")]
rows = []
for first, second in PAIRS:
    p1, p2 = predictions[first]["probabilities"], predictions[second]["probabilities"]
    row = {"comparison": f"{R.MODELS[second].label} vs {R.MODELS[first].label}"}
    for metric in ["binary macro-F1", "category macro-F1"]:
        b = S.paired_bootstrap(TARGETS, p1, p2, metric, n=BOOTSTRAP_SAMPLES)
        row[f"Δ {metric}"] = b["difference"]
        row[f"95% CI ({metric})"] = f"[{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]"
    m = S.mcnemar(TARGETS, p1, p2)
    row["only first right"], row["only second right"], row["McNemar p"] = (
        m["only first right"], m["only second right"], m["p_value"])
    rows.append(row)
COMPARISONS = pd.DataFrame(rows).set_index("comparison")
COMPARISONS
""")

md(r"""
- **C vs B** (does synthetic pre-training help?): for SigLIP (+0.005, p = 1) and EfficientNet
  (+0.025, p = 0.26) the gain is within noise. For the CNN, C is *worse* than B (−0.057, interval
  excluding 0, p = 0.03); with eleven comparisons and the CNN's unstable validation curve, this
  is weak evidence.
- **C vs A** (does real data help?): large and clear for SigLIP and EfficientNet (+0.31 and
  +0.33, p < 1e-20). For the CNN, +0.16 binary macro-F1 (interval excluding 0), but the
  categories do not improve: the CNN learns almost no categories in either regime.
- **Across families**: SigLIP C beats EfficientNet C on the binary decision (+0.08, p = 0.0002);
  on the categories its +0.07 is not clear-cut (interval −0.01 to +0.15). Both pretrained
  families beat the CNNs on the categories by a wide margin; EfficientNet C vs CNN B on the
  binary decision is within noise (p = 0.25).
""")

# =====================================================================================
md(r"""
## 14. From synthetic to real: the domain gap

For the A models, the score on synthetic validation (where they were selected) against the score
on real charts. A model can be good on synthetic charts and near chance on real ones.
""")

code(r"""
rows = []
for family in R.FAMILIES:
    key = f"{family}_A"
    h = HISTORIES[key]
    synthetic = h[(h.validation == "synthetic") & h.selected].val_binary_macro_f1.iloc[-1]
    v = validation[key]
    rows.append({"model": R.MODELS[key].label,
                 "synthetic validation (selected epoch)": synthetic,
                 "real validation": M.evaluate(v["targets"], v["probabilities"])["binary"]["macro_f1"] if v else np.nan,
                 "real test": RESULTS[key]["binary macro-F1"]})
gap = pd.DataFrame(rows).set_index("model")
gap["gap (synthetic − real test)"] = gap["synthetic validation (selected epoch)"] - gap["real test"]
display(Markdown("**Binary macro-F1 of the synthetic-only models**"))
gap
""")

md(r"""
Synthetic charts are cleaner and more uniform than real ones (one plotting library, a few
templates, no photos, no annotations). The A models learn the synthetic look of each misleader
and lose 0.16-0.25 macro-F1 on real charts. Fine-tuning on real charts (C) closes the gap, but
then C ends up close to B: on this data, the 1,708 real charts carry most of the signal.
""")

# =====================================================================================
md(r"""
## 15. The models on the website

The website (`chart-check` on Cloud Run) serves the best model of each family: **SigLIP C**
(default), **EfficientNet C** and **CNN B**, each with the same preprocessing as here.

Looking at how these three behave led to three changes on the website. For each one, the cells
below first show the problem, then the change:

1. **calibrated scores** (temperature scaling);
2. **"Analyze anyway"**, when the chart detector turns a chart away;
3. **a rule-based check of the value axis**, because no model reads the axis.

### 15.1 Over-confident scores

What a visitor sees is a probability: if the model says 0.999, it should almost never be wrong.
For each website model on the 500 test charts: how many raw scores are that extreme, and how
many of those near-certain answers are wrong.
""")

code(r"""
SERVED_KEYS = ["siglip_C", "efficientnet_C", "cnn_B"]
rows = []
for key in SERVED_KEYS:
    p, y = predictions[key]["probabilities"][:, 0], TARGETS[:, 0] == 1
    extreme = (p >= 0.99) | (p <= 0.01)
    wrong = (p >= 0.5) != y
    rows.append({"model": R.MODELS[key].label, "scores ≥ 0.99 or ≤ 0.01": int(extreme.sum()),
                 "… of which wrong": int((extreme & wrong).sum()), "all wrong answers": int(wrong.sum())})
pd.DataFrame(rows).set_index("model")
""")

md(r"""
SigLIP gives an extreme score to most charts, and some of those near-certain answers are wrong:
a visitor would read "99.9 % misleading" for a chart that is not.

**The change: temperature scaling.** The website divides each logit by a temperature T before
the sigmoid, with T chosen on the **395 validation charts only** (lowest log-loss; for the
categories, on the misleading validation charts). Dividing by T > 0 keeps the sign of every
logit, so **no decision, ranking or AUC changes**: only the confidence does. Below, T is
re-fitted from the saved validation predictions, compared with the values the website uses,
then measured on test.
""")

code(r"""
from chart_check.api import cnn as api_cnn, efficientnet as api_effnet, siglip as api_siglip

SERVED = {"siglip_C": api_siglip.TEMPERATURES, "efficientnet_C": api_effnet.TEMPERATURES,
          "cnn_B": api_cnn.TEMPERATURES}


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def log_loss(z, y):
    return float(np.mean(np.logaddexp(0, z) - y * z))


def fit_temperature(z, y):
    grid = np.exp(np.linspace(np.log(0.25), np.log(20), 2000))
    return float(grid[np.argmin([log_loss(z / t, y) for t in grid])])


def ece(z, y):
    # expected calibration error of the decision, in confidence bins
    p = 1 / (1 + np.exp(-z)); confidence = np.where(p >= 0.5, p, 1 - p); right = (p >= 0.5) == y
    bins = np.digitize(confidence, [0.6, 0.7, 0.8, 0.9, 0.99])
    return float(sum((bins == b).mean() * abs(right[bins == b].mean() - confidence[bins == b].mean())
                     for b in np.unique(bins)))


rows, curves = [], {}
for key, served in SERVED.items():
    v, t = validation[key], predictions[key]
    zv, yv = logit(v["probabilities"][:, 0]), v["targets"][:, 0]
    zt, yt = logit(t["probabilities"][:, 0]), t["targets"][:, 0]
    misleading = yv == 1
    refit_binary = fit_temperature(zv, yv)
    refit_categories = fit_temperature(logit(v["probabilities"][misleading, 1:]).ravel(),
                                       v["targets"][misleading, 1:].ravel())
    T = served["binary"]
    raw, scaled = 1 / (1 + np.exp(-zt)), 1 / (1 + np.exp(-zt / T))
    wrong = (raw >= 0.5) != (yt == 1)
    rows.append({"model": R.MODELS[key].label, "T binary (website)": T, "T binary (re-fitted)": refit_binary,
                 "T categories (website)": served["categories"], "T categories (re-fitted)": refit_categories,
                 "test log-loss raw": log_loss(zt, yt), "test log-loss scaled": log_loss(zt / T, yt),
                 "test ECE raw": ece(zt, yt), "test ECE scaled": ece(zt / T, yt),
                 "scores ≥0.99 or ≤0.01 raw": np.mean((raw >= .99) | (raw <= .01)),
                 "… scaled": np.mean((scaled >= .99) | (scaled <= .01)),
                 "near-certain wrong answers raw": int((wrong & ((raw >= .99) | (raw <= .01))).sum()),
                 "… scaled": int((wrong & ((scaled >= .99) | (scaled <= .01))).sum()),
                 "decisions changed": int(((raw >= .5) != (scaled >= .5)).sum())})
    curves[R.MODELS[key].label] = {"raw": (yt, raw), f"T = {T}": (yt, scaled)}
CALIBRATION = pd.DataFrame(rows).set_index("model")
display(CALIBRATION.T)
show(plots.reliability(curves, "Calibration on the real test (closer to the diagonal = better)"), "calibration")
""")

md(r"""
The temperatures re-fitted here from the saved validation predictions match the website's
(up to rounding). Scaling roughly halves SigLIP's test log-loss, cuts the calibration error (ECE)
from about 9 % to 2-3 % for all three models and moves the reliability curves onto the diagonal,
without changing a single decision.

**For the presentation: how often do the three website models agree?**
""")

code(r"""
decisions = np.stack([predictions[k]["probabilities"][:, 0] >= 0.5 for k in SERVED_KEYS], 1)
truth = TARGETS[:, 0] == 1
agree = decisions.all(1) | (~decisions).all(1)
majority = decisions.sum(1) >= 2
pd.DataFrame({
    "charts": [agree.sum(), (~agree).sum(), len(truth)],
    "SigLIP C accuracy": [(decisions[agree, 0] == truth[agree]).mean(),
                          (decisions[~agree, 0] == truth[~agree]).mean(), (decisions[:, 0] == truth).mean()],
    "majority vote accuracy": [(majority[agree] == truth[agree]).mean(),
                               (majority[~agree] == truth[~agree]).mean(), (majority == truth).mean()],
}, index=["the three website models agree", "they disagree", "all test charts"])
""")

md(r"""
When the three website models agree (about 72 % of the charts), SigLIP C is right 94 % of the
time; when they disagree it drops to about 75 %. A majority vote does *not* beat SigLIP C alone:
the two weaker models are wrong together too often.

### 15.2 Charts turned away by the chart detector

Before any model runs, the website's chart detector (an EfficientNet-B0 in
`gs://charts_models/chart_detector/`) checks that the upload is a chart at all, and refuses
scores below 0.2. With `RUN_CHART_DETECTOR` (and the real data), the next cell runs it on the
500 real test charts, which are all charts.
""")

code(r"""
from chart_check.api.main import DEFAULT_CHART_THRESHOLD

if RUN_CHART_DETECTOR and P.real_dataset() is not None:
    from chart_check.api.predictor import ChartDetector
    from chart_check.preprocessing import prepare_image

    detector = ChartDetector(R.fetch(
        "chart_detector/efficientnet_b0_chart_detector_bin/deployment/chart_detector.keras"))
    chart_scores = []
    images = [image for _, image in P.real_images("test")]
    for start in range(0, len(images), 32):
        batch = np.stack([np.asarray(prepare_image(i), dtype=np.float32) for i in images[start:start + 32]])
        chart_scores.append(np.clip(np.asarray(detector.model(batch, training=False)).reshape(-1), 0, 1))
    chart_scores = np.concatenate(chart_scores)
    refused = chart_scores < DEFAULT_CHART_THRESHOLD
    test_order = P.real_manifest().query("split == 'test'")
    refused_misleading = int(P.targets(test_order)[refused, 0].sum())
    print(f"Refused as 'not a chart': {refused.sum()} of {len(refused)} real test charts "
          f"({refused_misleading} of them misleading). Threshold {DEFAULT_CHART_THRESHOLD}.")
else:
    print("Not run (RUN_CHART_DETECTOR is False or the real data is missing). "
          "Measured with this cell: 20 of the 500 test charts refused, 19 of them misleading.")
""")

md(r"""
About 4 % of real charts are turned away, almost all of them misleading ones, and the visitor
then got no result at all.

**The change: "Analyze anyway".** After a "this doesn't look like a chart" answer, the visitor
can now ask for the analysis anyway (`/predict?skip_chart_check=true`); the result then says
that the chart check had doubts.

### 15.3 Truncated axes: no model reads the axis

Section 11 showed that the axis misleaders are the hard ones. The direct test: the same bar chart
drawn twice, once with the value axis from zero and once truncated, in three styles (18 pairs,
drawn by `chart_check_experiments/drawn.py`). A model that reads the axis should call the
truncated version misleading and warn "truncated axis" on it, and not on the other.
""")

code(r"""
from chart_check_experiments import drawn

PAIRS_DRAWN = drawn.pairs()
truncated_axis = 1 + LABELS.index("truncated axis")
show(plots.preprocessing_examples({"truncated": np.asarray(PAIRS_DRAWN[0][1].convert("RGB")),
                                   "from zero": np.asarray(PAIRS_DRAWN[0][2].convert("RGB"))},
                                  "One of the 18 drawn pairs"), "drawn_pair")
rows = []
for key in SERVED_KEYS:
    model = I.load(key)
    t = model.predict([pair[1] for pair in PAIRS_DRAWN])
    z = model.predict([pair[2] for pair in PAIRS_DRAWN])
    warn_t = (t[:, 0] >= 0.5) & (t[:, truncated_axis] >= 0.5)
    warn_z = (z[:, 0] >= 0.5) & (z[:, truncated_axis] >= 0.5)
    rows.append({"model": R.MODELS[key].label,
                 "'misleading': truncated / from zero": f"{(t[:, 0] >= .5).sum()} / {(z[:, 0] >= .5).sum()}",
                 "'truncated axis' warning: truncated / from zero": f"{warn_t.sum()} / {warn_z.sum()}",
                 "pairs told apart (only the truncated one misleading)": int(((t[:, 0] >= .5) & (z[:, 0] < .5)).sum()),
                 "mean |change| of P(misleading)": float(np.abs(t[:, 0] - z[:, 0]).mean())})
    del model
pd.DataFrame(rows).set_index("model")
""")

code(r"""
# The same blindness on the real test: "truncated axis" warnings (misleading ≥ 0.5 and the
# category ≥ 0.5, as the website shows them) on the 43 truncated test charts and on the others.
truncated_test = TARGETS[:, truncated_axis] == 1
rows = []
for key in SERVED_KEYS:
    p = predictions[key]["probabilities"]
    warn = (p[:, 0] >= 0.5) & (p[:, truncated_axis] >= 0.5)
    rows.append({"model": R.MODELS[key].label, f"warned, of the {truncated_test.sum()} truncated": int((warn & truncated_test).sum()),
                 "warned on other charts": int((warn & ~truncated_test).sum())})
pd.DataFrame(rows).set_index("model")
""")

md(r"""
No model reads the axis. SigLIP calls all 36 charts misleading and warns "truncated axis" on
every one of them, truncated or not; the CNN never gives that warning; EfficientNet warns on 6
truncated and 4 zero-based charts. At most 3 of the 18 pairs are told apart, and the probability
of "misleading" moves by about 0.1 on average between a pair's two charts. On the real test, the
CNN never warns about a truncated axis and SigLIP finds about a third of them. The models
recognise the *look* of charts that are often truncated, not the axis values.

**The change: a rule-based check of the value axis**, separate from the models, with **no
training** (`src/chart_check/axis_check.py`, `docs/axis_check.md`):

1. Tesseract (OCR) reads the numbers in the image.
2. Numbers lined up in a column, evenly spaced, growing upward on a straight line, are the value
   axis. Misread numbers off the line are dropped; years, log scales, values that are not
   multiples of the step and negative values give *unknown*.
3. The bars are blocks of one colour, taller than a third of a tick step, that stop on the same
   row; the lowest such row is the line they stand on. No bars (a line or pie chart) gives
   *unknown*.
4. The axis value at that line decides: about 0 is *from zero*, above 0 is *truncated*.
   Horizontal bars are read the same way after a quarter turn.

On the website it runs **on request**: under every result a "Read the axis (OCR)" button calls
`/check-axis`, and the page shows the answer (truncated, from zero, or could not be read). The
check never changes the model's scores or decision. With `RUN_AXIS_CHECK` (and Tesseract
installed), the next cell runs it on the same 18 drawn pairs.
""")

code(r"""
from chart_check import axis_check

if RUN_AXIS_CHECK and axis_check.available():
    found = [{"axis": axis, "answer": axis_check.check_axis(image).status}
             for _, truncated, zero in PAIRS_DRAWN for axis, image in [("truncated", truncated), ("from zero", zero)]]
    display(pd.crosstab(pd.DataFrame(found)["axis"], pd.DataFrame(found)["answer"]))
else:
    print("Axis check not run (RUN_AXIS_CHECK is False or Tesseract is not installed).")

# Recorded results (docs/axis_check.md): rules set on the real validation bar charts,
# then measured once on the real test bar charts.
AXIS_CHECK = pd.DataFrame({
    "bar charts": [36, 146, 175],
    "truncated found": ["18 of 18", "6 of 25", "10 of 31"],
    "flags on charts not labelled truncated": ["0 of 18", "3 of 121", "6 of 144"],
}, index=["drawn pairs (zero vs truncated)", "real validation", "real test"])
AXIS_CHECK
""")

md(r"""
On the drawn pairs the check is never wrong: it finds all 18 truncated axes and calls 15 of the
18 zero-based ones *from zero* (3 *unknown*). On real charts it is cautious: it finds about a
third of the truncated axes on test and is right on 10 of its 16 flags. Most real charts give
*unknown* (no numbers on the axis; small, rotated or blurry labels). Its errors on test are 3D
bars, value labels printed above the bars and read as an axis, and very small stacked bars.

**Before and after, with each website model** (recorded in `docs/axis_check.md`: the check run on
all 500 test charts; "before" is the table above, "after" = the model's warning or the check's flag):

| Deployed model | "Truncated axis" warning on the 43 truncated test charts | Same warning on other charts | Verdict accuracy (500 charts) |
|---|---|---|---|
| CNN B | 0 → 12 | 0 → 14 | 79.4 % → 79.4 % |
| EfficientNet C | 8 → 16 | 12 → 24 | 81.8 % → 81.8 % |
| SigLIP C | 15 → 20 | 6 → 18 | 88.6 % → 88.4 % |

The check gives the right reason for more truncated charts, above all to the weaker models, but
its flags are wrong about as often as right, and the misleading / clean verdict barely moves: the
models already call most truncated charts misleading. It explains; it is not a better detector.
""")

# =====================================================================================
md(r"""
## 16. Conclusions and limits

**Conclusions**

1. A pretrained backbone matters most: with real training data (B and C), SigLIP (image-text
   pretraining) beats EfficientNet (ImageNet), which beats a CNN trained from scratch.
2. Real training data matters next: synthetic-only models (A) barely transfer to real charts.
3. Synthetic pre-training before real training (C) gives at most a small gain over real-only (B),
   within sampling noise on 500 test charts (and for the CNN, a loss).
4. Detecting *that* a chart is misleading works (SigLIP C: binary macro-F1 0.87, ROC-AUC 0.95);
   naming *why* is much harder (category macro-F1 at most 0.47), especially for misleaders that
   require reading the axis.

**Limits**

- **500 test charts, few per category.** Several categories have 5-15 test charts; their F1 can
  move by 0.2 with two charts.
- **One run per model.** Each model was trained once (seed 42); the variation between runs is
  not measured, and for the CNN it is visibly large (section 10).
- **The website's choice of model per family** (EfficientNet C, CNN B) was made after seeing the
  test results, so those two test scores are slightly optimistic. SigLIP C and all A/B/C rows
  above were selected on validation only.
- **The axis is not read.** The models do not react to where the value axis starts
  (section 15.3). The website's rule-based OCR check covers part of this, for bar charts only: it
  finds about a third of the truncated axes on the real test, and stays silent when it cannot
  read the axis.
- **Calibration** was fitted on Misviz validation charts; on charts unlike Misviz the scores may
  again be over-confident.
""")

def notebook():
    cells = []
    for kind, text in CELLS:
        cell = {"cell_type": kind, "id": f"cell-{len(cells):02d}", "metadata": {},
                "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}}


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(notebook(), indent=1, ensure_ascii=False) + "\n")
    print(f"Wrote {OUTPUT} ({len(CELLS)} cells)")
