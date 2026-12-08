"""Build notebooks/EfficientNet_B0_final_A_B_C.ipynb — the clean, presentation-ready report.

Run All = read-only retrieval from the saved, verified checkpoints/predictions (+ figures saved to
runs/v1_seed42/figures). Every expensive or first-time step (environment, cache, training, test
evaluation) is present but commented out with '#'.
"""
import json
import sys
from pathlib import Path

OUT = Path(__file__).parent / "notebooks"
KERNEL = {"kernelspec": {"name": "effnet-aligned-tf", "display_name": "EfficientNet aligned (TF GPU)", "language": "python"},
          "language_info": {"name": "python"}}
INTERP = json.loads(Path(sys.argv[1]).read_text()) if len(sys.argv) > 1 else {}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


def interp(key):
    return md(INTERP.get(key, f"**Interpretation.** _(to be written from the outputs above: {key})_"))


cells = [
md('''
# Chart Check — EfficientNet-B0: three experiments A · B · C on the shared protocol

**What this notebook is.** The final, clean report of the EfficientNet-B0 experiments aligned with the
team's shared protocol (same data, same 500-image real test, same metrics as SigLIP). It shows, in this
order: **A** (synthetic-only), **B** (real-only), **C** (synthetic → real), then the comparison, the
12-category analysis (slide-11 style), statistical tests, failure analysis, visual explanations and the
EfficientNet-vs-SigLIP comparison.

**How to run it.**

| You want to… | Do this |
|---|---|
| see / reproduce the results from the saved checkpoints (us) | **Run All**. Every active cell only *reads* the saved runs; nothing is trained, no checkpoint or test prediction is rewritten. Figures are saved to `runs/v1_seed42/figures/`. ≈ 3 min on the P4. |
| run everything from scratch (first time, new VM) | follow the cells whose code is commented with `#` (environment → cache → training C → training B → test evaluation), un-commenting one at a time. They are at the start of section 1 and inside the A/B/C sections, and are collected in the appendix. |

**Kernel:** `EfficientNet aligned (TF GPU)` (venv `~/.venvs/effnet-aligned-tf`; the default kernel cannot use the GPU on this VM).

> Training order was **C → B** (A is C's synthetic-stage checkpoint, so it only exists after C's synthetic
> stage). The report order is **A → B → C** for readability.

**Contents.** 1 Environment · 2 Saved artefacts · 3 Protocol and data · 4 Architecture and training setup ·
5 Model recovery from checkpoints · 6 Model A · 7 Model B · 8 Model C · 9 A/B/C comparison ·
10 All 12 categories · 11 Ranking and pipeline · 12 Is the difference real? · 13 Where the models fail ·
14 What the model looks at · 15 Secondary checkpoints · 16 EfficientNet vs SigLIP · 17 Conclusions · Appendix
'''),

md('''
## 1 · Environment, imports and switches

The first cell is the **first-time setup**, deliberately commented out. The second cell is what we run
every time.
'''),
code('''
# ---------------- FIRST-TIME SETUP ONLY — deliberately inactive (remove the leading '#' to run) ----------------
# The default VM TensorFlow cannot use the Tesla P4 (CUDA 13 system libraries); use a separate venv + kernel.
# !python3 -m venv ~/.venvs/effnet-aligned-tf
# !~/.venvs/effnet-aligned-tf/bin/pip install "tensorflow[and-cuda]==2.21.0" "nvidia-cudnn-cu12==9.3.0.75" \\
#       scikit-learn pandas matplotlib pillow datasets ipykernel scipy
# # cuDNN MUST stay at 9.3.0.75: newer cuDNN 9.x fails every convolution on Pascal GPUs (status 5003).
# !~/.venvs/effnet-aligned-tf/bin/python -m ipykernel install --user --name effnet-aligned-tf \\
#       --display-name "EfficientNet aligned (TF GPU)"
# # Then add to ~/.local/share/jupyter/kernels/effnet-aligned-tf/kernel.json:
# #   "env": {"LD_LIBRARY_PATH": "<venv>/lib/python3.*/site-packages/nvidia/*/lib joined with ':'"}
# # (or `source effnet_aligned/gpu_env.sh` in a shell), restart JupyterLab and pick this kernel.
#
# # Code + configuration + protocol packages live in /home/jupyter/efficientnet_aligned (copy that folder,
# # or restore it from the backup):
# !gcloud storage cp -r gs://charts_models/efficientnet_b0/shared_protocol/v1_seed42 /home/jupyter/efficientnet_aligned/runs/
'''),
code('''
# ---------------- EVERY RUN: imports, paths, safe switches ----------------
import os, sys, json, time, warnings
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown

WORKSPACE = Path("/home/jupyter/efficientnet_aligned")
CONFIG = WORKSPACE / "configs" / "aligned_v1.json"
sys.path.insert(0, str(WORKSPACE))
from effnet_aligned.gpu import configure_gpu
from effnet_aligned.experiments import Workspace
from effnet_aligned import report as R
from effnet_aligned.storage import sha256_file

CFG = json.loads(CONFIG.read_text())
RUN = WORKSPACE / "runs" / CFG["run_id"]                    # runs/v1_seed42
FIGURES = RUN / "figures"                                    # slide-ready PNGs written by this notebook
BACKUP = f"{CFG['paths']['cloud_backup_prefix']}/{CFG['run_id']}"
TAGS = ["A", "B", "C"]                                       # report order
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.precision", 4)
plt.rcParams.update({"figure.dpi": 100, "axes.titlesize": 11})

# Switches: the defaults are read-only. Training / test evaluation are NOT switches here — they are the
# commented cells (see the A/B/C sections and the appendix), so Run All can never start them.
RESTORE_MISSING_FROM_BACKUP = True    # if a saved artefact is missing locally, copy it from the verified cloud backup
print(configure_gpu())
print("run folder:", RUN, "| exists:", RUN.is_dir())
'''),

md('''
## 2 · Saved artefacts: completed phases, selected checkpoints, verified backups

**What the cell does.** For every training phase it reads `COMPLETE.json` (written only when a phase ends
normally), checks that the selected checkpoint file still has the recorded SHA-256, and checks that the
cloud backup recorded the same file as MD5-verified. If a file is missing locally it is restored from
`gs://charts_models/efficientnet_b0/shared_protocol/v1_seed42/` (read-only retrieval).
'''),
code('''
import subprocess
def ensure_local(path: Path):
    """Restore one missing artefact from the verified cloud backup (never overwrites an existing file)."""
    if path.exists() or not RESTORE_MISSING_FROM_BACKUP:
        return path.exists()
    remote = f"{BACKUP}/{path.relative_to(RUN).as_posix()}"
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = subprocess.run(["gcloud", "storage", "cp", "--no-clobber", remote, str(path)], capture_output=True).returncode == 0
    print(("restored " if ok else "MISSING (not in backup) ") + str(path))
    return ok

manifest = json.loads((RUN / "backup_manifest.json").read_text())
rows = []
for exp, phases in [("sequential", ["synthetic_head_warmup", "synthetic_adaptation", "real_adaptation"]),
                    ("real_only", ["head_warmup", "real_adaptation"])]:
    for p in phases:
        d = RUN / exp / p
        for f in ["COMPLETE.json", "history.csv", "best_primary.weights.h5", "best_category.weights.h5"]:
            ensure_local(d / f)
        info = json.loads((d / "COMPLETE.json").read_text())
        ck = d / "best_primary.weights.h5"
        backed = manifest.get(str(ck), {})
        rows.append({"experiment folder": exp, "phase": p, "kind": info["kind"], "epochs run": info["epochs_completed"],
                     "stop": info["stop_reason"], "selected epoch": info["best_epoch"],
                     "val binary macro-F1": info["best_score"], "validation split": info["validation_split"]["name"],
                     "minutes": info["wall_seconds"] / 60,
                     "checkpoint SHA-256 ok": sha256_file(ck) == info["best_primary_sha256"],
                     "cloud backup verified": bool(backed.get("verified"))})
phases_table = pd.DataFrame(rows)
display(phases_table)
assert phases_table["checkpoint SHA-256 ok"].all()
print("A = sequential/synthetic_adaptation (selected on synthetic validation) | B = real_only/real_adaptation | C = sequential/real_adaptation")
'''),

md('''
## 3 · Protocol and data

**Shared protocol (identical for EfficientNet, SigLIP and the scratch CNN).**
* **Synthetic training:** the shared 10k manifest (`synthetic_train_10k.jsonl`, SHA-256 `89d9310c…3bcf`):
  10,000 images, 6,116 misleading / 3,884 clean, original synthetic `train` partition only.
* **Synthetic validation:** the original synthetic `val` partition, all 1,858 images.
* **Real:** the shared real manifest through the official `load_real_protocol.py`: train 1,708 /
  validation 395 / **test 500** (`real/validation/34` excluded). The test was used **once**, after all
  checkpoints had been selected on validation.

**What the cell does.** Loads both packages and re-runs every integrity check (hashes, sizes, disjointness,
exclusion, label alignment with the original annotations). Any failure raises. ≈ 1 minute.
'''),
code('''
ws = Workspace(CONFIG, backup=False, log=lambda m: None)
summary = ws.protocol.summary()
CATS = ws.protocol.categories
print(f"{summary['checks_passed']}/{summary['checks_total']} protocol checks passed")
display(pd.DataFrame(summary["splits"]).T[["n", "misleading", "ids_sha256"]])
dist = ws.protocol.category_table()
display(dist.T)
fig, ax = plt.subplots(figsize=(12, 4))
share = dist[CATS].div(dist["misleading"], axis=0)
share.T.plot.bar(ax=ax, width=.8, color=["#d6bcfa", "#b794f4", "#90cdf4", "#4299e1", "#2b6cb0"][:len(share)])
ax.set_ylabel("share of misleading charts with the issue"); ax.set_title("Category frequency per partition (synthetic vs real distributions differ)")
ax.spines[["top", "right"]].set_visible(False); plt.xticks(rotation=35, ha="right"); plt.tight_layout()
R.save(fig, FIGURES, "00_category_frequency_per_partition"); plt.show()
'''),
interp("data"),

md('''
## 4 · Architecture and training setup (identical for A, B and C)

* **Backbone:** Keras `EfficientNetB0(include_top=False, weights="imagenet")`, 224×224 input. Preprocessing:
  white alpha composite → `ImageOps.pad` to 224 (LANCZOS, white padding, aspect ratio kept) → uint8 0–255
  (Keras EfficientNet rescales internally). Identical to the deployed `chart_check.preprocessing.prepare_image`.
* **Heads:** GlobalAveragePooling → Dropout 0.2 → `Dense(1)` binary logit + `Dense(12)` category logits
  (13 raw logits; sigmoid only at evaluation; independent sigmoids, so several issues can co-occur).
* **Objective:** unweighted binary BCE + conditional category BCE (category loss only on charts that are
  truly misleading).
* **Phases:** (1) head warm-up — backbone frozen, Adam 1e-3, on cached frozen features; (2) partial
  fine-tuning — `block6*`, `block7*`, `top_conv` + heads, Adam 1e-5. **BatchNorm frozen in every phase.**
* **Selection / stopping:** validation **binary macro-F1 at threshold 0.5**; ≤ 50 epochs per phase,
  patience 20, seed 42. Secondary checkpoint by validation category macro-F1 (analysis only).
'''),
code('''
arch = {}
for exp, p in [("sequential", "synthetic_head_warmup"), ("sequential", "synthetic_adaptation")]:
    a = json.loads((RUN / exp / p / "COMPLETE.json").read_text())["architecture"]
    arch[a["phase_kind"]] = {k: a[k] for k in ["total_params", "trainable_params", "non_trainable_params",
                             "bn_layers", "bn_trainable_layers", "backbone_trainable_block_groups", "output_semantics"]}
display(pd.DataFrame(arch))
experiments = pd.DataFrame({
  "A · synthetic-only": {"initialisation": "ImageNet", "training data": "10,000 synthetic", "phases": "synthetic warm-up → synthetic partial FT",
                         "selection validation": "1,858 synthetic val", "extra training for A": "none (it is C's synthetic-stage checkpoint)"},
  "B · real-only":      {"initialisation": "ImageNet", "training data": "1,708 real", "phases": "real warm-up → real partial FT",
                         "selection validation": "395 real val", "extra training for A": "—"},
  "C · synthetic → real": {"initialisation": "ImageNet", "training data": "10,000 synthetic, then 1,708 real",
                         "phases": "synthetic warm-up → synthetic partial FT → real partial FT",
                         "selection validation": "synthetic val, then 395 real val", "extra training for A": "—"}})
display(experiments)
'''),

md('''
## 5 · Recover the selected models from their checkpoints

**What the cell does.** Rebuilds the architecture, loads the three **selected** checkpoints (SHA-256
verified), re-predicts the 500 test images and checks that the new logits equal the saved test predictions.
This proves that the saved files reproduce the reported numbers. It does not write anything.
'''),
code('''
from effnet_aligned.model import build_model
from effnet_aligned.train import predict_logits
test_images = ws.images("real_test")           # local uint8 cache built at evaluation time
models, rows = {}, []
def recover(tag):
    sel = R.selected(RUN, tag)
    assert sha256_file(sel["checkpoint"]) == sel["sha256"], f"{tag}: checkpoint hash mismatch"
    m, _, _ = build_model(weights="imagenet", seed=CFG["training"]["seed"])
    m.load_weights(sel["checkpoint"])
    saved = R.load_predictions(RUN, tag)
    assert list(saved["image_ids"]) == ws.protocol["real_test"].ids
    return m, sel, float(np.abs(predict_logits(m, test_images) - saved["logits"]).max())
for tag in TAGS:
    with R.quiet_native_stderr():               # hides harmless XLA "PTX fallback" C++ warnings on the P4
        m, sel, diff = recover(tag)
    models[tag] = m
    rows.append({"model": R.NAMES[tag], "checkpoint": str(Path(sel["checkpoint"]).relative_to(RUN)),
                 "SHA-256": sel["sha256"][:16] + "…", "selected epoch": sel["selected_epoch"],
                 "val binary macro-F1 at selection": sel["validation_binary_macro_f1"], "max |Δ logit| vs saved test predictions": diff})
display(pd.DataFrame(rows))
assert all(r["max |Δ logit| vs saved test predictions"] < 1e-3 for r in rows)
print("All three checkpoints reproduce the saved test predictions.")
'''),
code('''
# Using a recovered model on any chart image (example — set a path and remove the '#'):
# from PIL import Image
# from effnet_aligned.preprocessing import prepare_image
# x = prepare_image(Image.open("/path/to/chart.png"))[None].astype("float32")      # same preprocessing as training
# p = R.M.sigmoid(models["C"](x, training=False).numpy())[0]
# print("P(misleading) =", round(p[0], 3)); print(sorted(zip(p[1:], CATS), reverse=True)[:3])
'''),
code('''
# Load every saved evaluation (read-only): predictions + metric reports for each model and split.
preds  = {t: R.load_predictions(RUN, t, "real_test") for t in TAGS}
test   = {t: R.load_report(RUN, t, "real_test") for t in TAGS}
val    = {t: R.load_report(RUN, t, "real_validation") for t in TAGS}             # A: reported only, not used to select
val_pr = {t: R.load_predictions(RUN, t, "real_validation") for t in TAGS}
syn_val_A = R.load_report(RUN, "A", "synthetic_validation")
analysis = {t: json.loads((R.eval_dir(RUN, t) / "category_analysis_real_test.json").read_text()) for t in TAGS}
def split_table(tag, splits):
    return pd.DataFrame({f"{name} (n={r['n']})": {"binary macro-F1": r["binary"]["macro_f1"], "binary accuracy": r["binary"]["accuracy"],
                                "binary ROC-AUC": r["binary"]["roc_auc"], "recall (misleading)": r["binary"]["recall"],
                                "specificity (clean)": r["binary"]["specificity"],
                                "category macro-F1 (conditional)": r["categories_conditional"]["macro_f1"],
                                "Hit@1": next(x["rate"] for x in r["ranking_conditional"] if x["metric"] == "hit1")}
                         for name, r in splits.items()}).round(3)
'''),

# ------------------------------------------------------------------------------------------ A
md('''
## 6 · Model A — synthetic-only (10k synthetic, never sees a real chart)

**How A is produced.** A is **not** a separate training run: it is C's selected checkpoint at the end of the
synthetic stage (`sequential/synthetic_adaptation/best_primary.weights.h5`), chosen on the 1,858 synthetic
validation images. It answers: *how far does synthetic data alone transfer to real charts?*
'''),
code('''
# ---------------- FIRST RUN ONLY — inactive. A needs C's synthetic stage (section 8), then:
# !cd /home/jupyter/efficientnet_aligned && source effnet_aligned/gpu_env.sh && \\
#   ~/.venvs/effnet-aligned-tf/bin/python -m effnet_aligned.evaluate_all --run-test --build-cache
# (evaluates A, B and C once on the locked test, only after every phase is COMPLETE; never re-selects)
'''),
code('''
fig = R.plot_learning_curves(RUN, "A", "Model A — learning curves (C's two synthetic phases; validation = synthetic val)")
R.save(fig, FIGURES, "A_learning_curves"); plt.show()
display(split_table("A", {"synthetic validation (selection)": syn_val_A, "real validation": val["A"], "real TEST": test["A"]}))
'''),
interp("A"),

# ------------------------------------------------------------------------------------------ B
md('''
## 7 · Model B — real-only (ImageNet → 1,708 real charts)

Same architecture, phases and hyper-parameters as C's real stage, but starting from the original ImageNet
backbone with fresh heads (no synthetic data at all).
'''),
code('''
# ---------------- FIRST RUN ONLY — inactive (≈ 6 min on the P4). Resumable: re-running continues from `latest`.
# !cd /home/jupyter/efficientnet_aligned && source effnet_aligned/gpu_env.sh && \\
#   nohup ~/.venvs/effnet-aligned-tf/bin/python -m effnet_aligned --experiment B --run-training --build-cache \\
#   > runs/train_B.out 2>&1 &
# Progress: !tail -n 5 /home/jupyter/efficientnet_aligned/runs/train_B.out
'''),
code('''
fig = R.plot_learning_curves(RUN, "B", "Model B — learning curves (validation = real val)")
R.save(fig, FIGURES, "B_learning_curves"); plt.show()
display(split_table("B", {"real validation (selection)": val["B"], "real TEST": test["B"]}))
'''),
interp("B"),

# ------------------------------------------------------------------------------------------ C
md('''
## 8 · Model C — sequential: ImageNet → 10k synthetic → 1,708 real

Three phases: synthetic head warm-up, synthetic partial fine-tuning (its selected checkpoint **is A**), then
partial fine-tuning on the same 1,708 real training charts as B, selected on the same real validation.
'''),
code('''
# ---------------- FIRST RUN ONLY — inactive (≈ 40 min on the P4). Resumable; COMPLETE phases are only restored.
# !cd /home/jupyter/efficientnet_aligned && source effnet_aligned/gpu_env.sh && \\
#   nohup ~/.venvs/effnet-aligned-tf/bin/python -m effnet_aligned --experiment C --run-training --build-cache \\
#   > runs/train_C.out 2>&1 &
# Progress: !tail -n 5 /home/jupyter/efficientnet_aligned/runs/train_C.out
'''),
code('''
fig = R.plot_learning_curves(RUN, "C", "Model C — learning curves (synthetic val for phases 1–2, real val for phase 3)")
R.save(fig, FIGURES, "C_learning_curves"); plt.show()
fig = R.plot_training_journey(RUN); R.save(fig, FIGURES, "C_training_journey_vs_B"); plt.show()
display(split_table("C", {"real validation (selection)": val["C"], "real TEST": test["C"]}))
'''),
interp("C"),

# ------------------------------------------------------------------------------------------ comparison
md('''
## 9 · A / B / C on the identical 500-image real test

All numbers below come from the checkpoints selected on validation; the threshold is fixed at 0.5.
Binary macro-F1 = mean of the F1 of the *clean* and *misleading* classes. Conditional category metrics
are computed on the 345 truly misleading test charts; pipeline metrics on all 500 with categories
suppressed where the binary head says "clean".
'''),
code('''
headline = R.headline_table(test)
display(headline.round(3))
headline.to_csv(FIGURES / "headline_metrics_real_test.csv")
fig = R.plot_headline_bars(test); R.save(fig, FIGURES, "01_headline_A_B_C"); plt.show()
fig = R.plot_confusions(test); R.save(fig, FIGURES, "02_confusion_matrices"); plt.show()
fig = R.plot_roc_pr(preds); R.save(fig, FIGURES, "03_roc_pr_curves"); plt.show()
'''),
code('''
fig = R.plot_calibration(preds); R.save(fig, FIGURES, "04_calibration"); plt.show()
fig = R.plot_threshold_sweep(val_pr, preds); R.save(fig, FIGURES, "05_threshold_sensitivity"); plt.show()
# Domain gap: A's score on synthetic vs real data
gap = pd.DataFrame({"synthetic validation": [syn_val_A["binary"]["macro_f1"], syn_val_A["categories_conditional"]["macro_f1"]],
                    "real validation": [val["A"]["binary"]["macro_f1"], val["A"]["categories_conditional"]["macro_f1"]],
                    "real test": [test["A"]["binary"]["macro_f1"], test["A"]["categories_conditional"]["macro_f1"]]},
                   index=["binary macro-F1", "category macro-F1 (conditional)"])
fig, ax = plt.subplots(figsize=(8, 3.4)); gap.T.plot.bar(ax=ax, color=["#8e9db4", "#4a5568"], rot=0)
for c in ax.containers: ax.bar_label(c, fmt="%.2f", fontsize=8)
ax.set_ylim(0, 1); ax.set_title("Model A — the synthetic → real domain gap"); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); R.save(fig, FIGURES, "06_domain_gap_A"); plt.show()
'''),
interp("comparison"),

# ------------------------------------------------------------------------------------------ categories
md('''
## 10 · All twelve categories — strengths, missed issues and imbalance

Slide-11 style view: conditional per-category F1 on the identical test (truly misleading charts only;
`n` = number of test charts with that issue). Few positives ⇒ wide uncertainty.
'''),
code('''
f1_table = R.per_category_table(test, "categories_conditional", "f1")
display(f1_table.round(3))
fig = R.plot_category_bars(f1_table, CATS, title="EfficientNet-B0 — all 12 categories, identical 500-image test")
R.save(fig, FIGURES, "07_per_category_f1_A_B_C"); plt.show()
ap_table = R.per_category_table(test, "categories_conditional", "AP")
fig = R.plot_category_bars(ap_table, CATS, xlabel="Conditional per-category average precision (threshold-free)",
                           title="Ranking quality per category (AP) — identical 500-image test")
R.save(fig, FIGURES, "08_per_category_AP_A_B_C"); plt.show()
'''),
code('''
for tag in TAGS:
    t = pd.DataFrame(test[tag]["categories_conditional"]["per_category"]).set_index("category")
    display(Markdown(f"**{R.NAMES[tag]}** — conditional per-category metrics (345 misleading test charts)"))
    display(t[["support", "predicted_positives", "true_positives", "precision", "recall", "f1", "AP", "ROC_AUC"]])
    a = analysis[tag]
    print("never predicted:", a["never_predicted"]); print("zero recall/F1:", a["zero_recall_or_f1"])
    print("prediction concentration:", a["concentration"])
'''),
code('''
# Does performance follow training frequency? (descriptive only: 12 points, no causal claim)
train_share = (dist.loc["real_train", CATS] / dist.loc["real_train", CATS].sum()) if "real_train" in dist.index else None
if train_share is not None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for tag in ["B", "C"]:
        ax.scatter(train_share.values, f1_table.loc[CATS, tag], color=R.PALETTE[tag], s=50, label=tag)
    for c in CATS:
        ax.annotate(c, (train_share[c], f1_table.loc[c, "C"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.4], ["1%", "2%", "5%", "10%", "20%", "40%"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter()); ax.set_xlabel("share of category labels in the real training set (log)"); ax.set_ylabel("test F1 (conditional)")
    ax.set_ylim(-0.02, 1); ax.legend(); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Category frequency vs test F1 (descriptive)", fontsize=10); plt.tight_layout()
    R.save(fig, FIGURES, "09_frequency_vs_f1"); plt.show()
'''),
interp("categories"),

# ------------------------------------------------------------------------------------------ ranking
md('''
## 11 · Ranking and the complete binary-gated pipeline

*Hit@1*: the highest-scoring category is one of the true issues (345 misleading charts). *Hit@2-any /
Both@2 / Recall@2*: charts with exactly two true issues. *Pipeline*: the website's behaviour — if the
binary head says clean, no category is shown, which counts as a failure.
'''),
code('''
rk = pd.DataFrame([{"model": t, "view": v, **x} for t in TAGS for v in ("conditional", "pipeline")
                   for x in test[t][f"ranking_{v}"]])
display(rk.pivot_table(index=["metric", "view"], columns="model", values="rate").round(3))
display(rk[["model", "view", "metric", "numerator", "denominator", "rate"]])
sm = pd.DataFrame({t: {f"{k} · {m}": v for k, d in analysis[t]["single_vs_multi_label"].items() if d for m, v in d.items()} for t in TAGS})
display(Markdown("**Single-label vs multi-label misleading test charts**")); display(sm.round(3))
'''),
interp("ranking"),

# ------------------------------------------------------------------------------------------ statistics
md('''
## 12 · Is the difference real? Paired tests on the same 500 images

* **Paired bootstrap** (2,000 resamples of the 500 test images, seed 42, the same resample for both
  models): 95% interval of the *difference* in binary macro-F1 and conditional category macro-F1.
* **Exact McNemar test** on per-image binary correctness at 0.5.

These quantify uncertainty from the finite test set only (one seed, one split; training randomness is not included).
'''),
code('''
pairs = [("B", "A"), ("C", "A"), ("C", "B")]
boot = R.paired_bootstrap(preds, pairs, n_boot=2000, seed=42)
display(boot.round(4))
fig = R.plot_bootstrap(boot); R.save(fig, FIGURES, "10_paired_bootstrap_ci"); plt.show()
display(R.mcnemar(preds, pairs).round(4))
'''),
interp("statistics"),

# ------------------------------------------------------------------------------------------ failures
md('''
## 13 · Where the models fail

Each truly misleading test chart is assigned to one outcome: missed by the binary head; detected but
wrong top-1 category; right top-1 but no true category reaches 0.5; multi-label partially recovered; exact
category set. Then a few concrete binary errors of C (most confident mistakes).
'''),
code('''
fig = R.plot_failure_taxonomy(analysis); R.save(fig, FIGURES, "11_failure_taxonomy"); plt.show()
display(pd.DataFrame({t: analysis[t]["failure_taxonomy"] for t in TAGS}))
'''),
code('''
def labels_of(row):  # true categories of one target row
    return [c for c, v in zip(CATS, row[1:]) if v > .5] or ["clean"]
def top_cat(p):
    j = int(np.argmax(p[1:])); return f"{CATS[j]} ({p[1 + j]:.2f})"
pc = preds["C"]; y = pc["targets"][:, 0] > .5; s = pc["probabilities"][:, 0]; ids = list(pc["image_ids"])
fp = np.where(~y & (s >= .5))[0]; fp = fp[np.argsort(-s[fp])][:4]
fn = np.where(y & (s < .5))[0];   fn = fn[np.argsort(s[fn])][:4]
sel = list(fp) + list(fn)
titles = [f"{'FALSE ALARM' if i in fp else 'MISSED'} · P={s[i]:.2f}\\n{ids[i]}\\ntrue: {', '.join(labels_of(pc['targets'][i]))[:40]}" for i in sel]
fig = R.plot_examples(test_images[sel], titles); R.save(fig, FIGURES, "12_C_most_confident_errors"); plt.show()
'''),
interp("failures"),

# ------------------------------------------------------------------------------------------ CAM
md('''
## 14 · What does the model look at? Class activation maps (binary head)

Because the head is GlobalAveragePooling → Dense, the binary logit is exactly the average over the 7×7
feature grid of `feature_map · w_binary + b`. Red regions push towards **misleading**, blue towards **clean**.
These maps are coarse (7×7) and show correlation, not a proof of reasoning.
'''),
code('''
tp = np.where(y & (s >= .5))[0]
picked, seen = [], set()
for i in tp[np.argsort(-s[tp])]:                       # most confident correct detections, one per category
    c = labels_of(pc["targets"][i])[0]
    if c not in seen: seen.add(c); picked.append(i)
    if len(picked) == 6: break
sel = picked + list(fp[:1]) + list(fn[:1])
with R.quiet_native_stderr():
    cams = R.class_activation_maps(models["C"], test_images[sel])
titles = [f"{'correct' if i in picked else ('FALSE ALARM' if i in fp else 'MISSED')} · P={s[i]:.2f}\\ntrue: {', '.join(labels_of(pc['targets'][i]))[:38]}\\npred top: {top_cat(pc['probabilities'][i])[:38]}" for i in sel]
fig = R.plot_cam_grid(test_images[sel], cams, titles); R.save(fig, FIGURES, "13_C_class_activation_maps"); plt.show()
'''),
interp("cam"),

# ------------------------------------------------------------------------------------------ secondary
md('''
## 15 · Secondary checkpoints (selected on validation **category** macro-F1) — analysis only

Kept separate and never substituted into the main comparison.
'''),
code('''
sec = {t: R.load_report(RUN, t, "real_test", kind="secondary") for t in TAGS}
sec_info = {t: json.loads((R.eval_dir(RUN, t, "secondary") / "evaluated_checkpoint.json").read_text()) for t in TAGS}
display(pd.DataFrame({R.NAMES[t]: {"selected epoch (category)": sec_info[t]["selected_epoch"],
        "binary macro-F1": sec[t]["binary"]["macro_f1"], "Δ vs primary": sec[t]["binary"]["macro_f1"] - test[t]["binary"]["macro_f1"],
        "category macro-F1 (conditional)": sec[t]["categories_conditional"]["macro_f1"],
        "Δ cat vs primary": sec[t]["categories_conditional"]["macro_f1"] - test[t]["categories_conditional"]["macro_f1"]} for t in TAGS}).round(4))
'''),

# ------------------------------------------------------------------------------------------ SigLIP
md('''
## 16 · EfficientNet-B0 vs SigLIP — same protocol, same 500 test images

SigLIP numbers are read from Letizia's final SigLIP report (`SigLIP-Final-Notebook`, copied unchanged to
`reference/siglip_final_20261207/`). Its real manifest has the same SHA-256 as ours (checked below), so the
test images are identical. Architectures, input resolution and training details differ by design.
'''),
code('''
REF = WORKSPACE / "reference" / "siglip_final_20261207"
assert json.loads((REF / "SOURCE.json").read_text())["real_manifest_sha256"] == CFG["protocol"]["real_manifest_sha256"]
sig = pd.read_csv(REF / "comparison.csv").set_index("experiment")
sig_cat = pd.read_csv(REF / "per_category_metrics.csv")
both = pd.DataFrame({
    **{f"EfficientNet {t}": {"binary macro-F1": test[t]["binary"]["macro_f1"], "binary ROC-AUC": test[t]["binary"]["roc_auc"],
                              "category macro-F1 (conditional)": test[t]["categories_conditional"]["macro_f1"],
                              "Hit@1": next(x["rate"] for x in test[t]["ranking_conditional"] if x["metric"] == "hit1")} for t in TAGS},
    **{f"SigLIP {t}": {"binary macro-F1": sig.loc[t, "macro_f1"], "binary ROC-AUC": sig.loc[t, "roc_auc"],
                        "category macro-F1 (conditional)": sig.loc[t, "conditional_macro_f1_all_12"],
                        "Hit@1": sig.loc[t, "conditional_hit_at_1"]} for t in TAGS}})
display(both.T.round(3))
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, key in zip(axes, ["binary macro-F1", "category macro-F1 (conditional)", "Hit@1"]):
    x = np.arange(3)
    b1 = ax.bar(x - .2, [both.loc[key, f"EfficientNet {t}"] for t in TAGS], .4, color=[R.PALETTE[t] for t in TAGS], hatch="//", edgecolor="white", label="EfficientNet-B0")
    b2 = ax.bar(x + .2, [both.loc[key, f"SigLIP {t}"] for t in TAGS], .4, color=[R.PALETTE[t] for t in TAGS], edgecolor="#2d3748", label="SigLIP")
    ax.bar_label(b1, fmt="%.2f", fontsize=8); ax.bar_label(b2, fmt="%.2f", fontsize=8)
    ax.set_xticks(x, TAGS); ax.set_ylim(0, 1); ax.set_title(key); ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(fontsize=8, loc="upper left")
fig.suptitle("EfficientNet-B0 (hatched) vs SigLIP (solid) — identical 500-image real test", fontsize=11); plt.tight_layout()
R.save(fig, FIGURES, "14_efficientnet_vs_siglip"); plt.show()
sc = sig_cat[(sig_cat.view == "conditional")].pivot(index="category", columns="experiment", values="f1")
cmp_cat = pd.DataFrame({"test support": f1_table["test support"], "EffNet B": f1_table["B"], "SigLIP B": sc["B"],
                        "EffNet C": f1_table["C"], "SigLIP C": sc["C"]}).loc[CATS]
display(cmp_cat.round(3))
fig = R.plot_category_bars(cmp_cat, CATS, tags=["EffNet C", "SigLIP C", "EffNet B", "SigLIP B"],
                           palette={"EffNet C": "#f6bad3", "SigLIP C": "#ec83ad", "EffNet B": "#a6e1eb", "SigLIP B": "#42bed3"},
                           labels={k: k for k in ["EffNet C", "SigLIP C", "EffNet B", "SigLIP B"]},
                           title="Per-category F1: EfficientNet-B0 vs SigLIP (same test)")
R.save(fig, FIGURES, "15_per_category_efficientnet_vs_siglip"); plt.show()
'''),
interp("siglip"),

# ------------------------------------------------------------------------------------------ conclusions
md('''
## 17 · Conclusions and limits
'''),
interp("conclusions"),
code('''
print("Slide-ready figures saved in", FIGURES)
for f in sorted(FIGURES.glob("*.png")): print(" ", f.name)
# Optional (inactive): copy the figures to the verified cloud backup.
# !gcloud storage cp -r {FIGURES} {BACKUP}/
'''),

# ------------------------------------------------------------------------------------------ appendix
md('''
## Appendix · Complete first-run recipe (all inactive)

Run these **once**, in this order, on a fresh VM. Each step is idempotent and refuses to overwrite
completed results (a different configuration needs a new `run_id` in `configs/aligned_v1.json`).
'''),
code('''
# 1) Environment: see the first cell of section 1 (venv + kernel with LD_LIBRARY_PATH; cuDNN 9.3.0.75).
#
# 2) Data (already on this VM): synthetic Misviz-synth under CFG['paths']['synthetic_image_root'] with
#    misviz_synth.json; real Misviz HF dataset under CFG['paths']['real_hf_dataset'].
#    Protocol packages (unchanged copies) under /home/jupyter/efficientnet_aligned/protocol/.
#
# 3) Verification + local uint8 image cache (no training, no test images):
#    open notebooks/00_setup_and_verification.ipynb and Run All  (≈ 10 min the first time)
#
# 4) Train C (synthetic warm-up → synthetic partial FT → real partial FT), then B. Both resumable.
# !cd /home/jupyter/efficientnet_aligned && source effnet_aligned/gpu_env.sh && \\
#   ~/.venvs/effnet-aligned-tf/bin/python -m effnet_aligned --experiment C --run-training --build-cache > runs/train_C.out 2>&1
# !cd /home/jupyter/efficientnet_aligned && source effnet_aligned/gpu_env.sh && \\
#   ~/.venvs/effnet-aligned-tf/bin/python -m effnet_aligned --experiment B --run-training --build-cache > runs/train_B.out 2>&1
#
# 5) ONE final evaluation on the locked 500-image test (A, B, C; primary + secondary checkpoints):
# !cd /home/jupyter/efficientnet_aligned && source effnet_aligned/gpu_env.sh && \\
#   ~/.venvs/effnet-aligned-tf/bin/python -m effnet_aligned.evaluate_all --run-test --build-cache > runs/eval_test.out 2>&1
#
# 6) Run All of this notebook.
'''),
md('''
**Where everything is.** Code: `effnet_aligned/` · config: `configs/aligned_v1.json` · runs:
`runs/v1_seed42/{sequential,real_only,synthetic_only,comparison,figures}` · image cache:
`/home/jupyter/efficientnet_aligned_cache/` (not backed up, rebuildable) · cloud backup (MD5-verified):
`gs://charts_models/efficientnet_b0/shared_protocol/v1_seed42/`. Historical EfficientNet notebooks and the deployed
model were not modified.
'''),
]

nb = {"cells": cells, "metadata": KERNEL, "nbformat": 4, "nbformat_minor": 5}
(OUT / "EfficientNet_B0_final_A_B_C.ipynb").write_text(json.dumps(nb, indent=1))
print("written", OUT / "EfficientNet_B0_final_A_B_C.ipynb", len(cells), "cells")
