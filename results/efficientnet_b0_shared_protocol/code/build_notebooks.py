"""Build the aligned-workflow notebooks (unexecuted; outputs are produced only when someone runs them)."""
import json
from pathlib import Path

OUT = Path(__file__).parent / "notebooks"
OUT.mkdir(exist_ok=True)
KERNEL = {"kernelspec": {"name": "effnet-aligned-tf", "display_name": "EfficientNet aligned (TF GPU)", "language": "python"},
          "language_info": {"name": "python"}}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


def save(name, cells):
    nb = {"cells": cells, "metadata": KERNEL, "nbformat": 4, "nbformat_minor": 5}
    (OUT / name).write_text(json.dumps(nb, indent=1))


SETUP = code('''
# Setup: safe to re-run after a kernel restart. Imports only -- nothing is trained or written here.
import sys, json, time
from pathlib import Path
WORKSPACE = Path("/home/jupyter/efficientnet_aligned")
CONFIG = WORKSPACE / "configs" / "aligned_v1.json"
sys.path.insert(0, str(WORKSPACE))
from effnet_aligned.gpu import configure_gpu
print(json.dumps(configure_gpu(), indent=1))       # must list the Tesla P4; if not, switch kernel (see section 0)
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
from effnet_aligned.experiments import Workspace
LOG = WORKSPACE / "runs" / "notebook.log"
def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"; print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f: f.write(line + "\\n")
''')

CAVEATS = md('''
**Comparison caveats (keep with every cross-architecture table).**
* These experiments do not isolate a single causal factor: validation domains differ (synthetic vs real),
  C has an extra training stage and much more computational exposure than B, and A never sees real data.
* Architecture-specific choices (preprocessing, learning rates, trainable layers) differ between EfficientNet,
  the scratch CNN and SigLIP by design; within EfficientNet, B and C share them.
* Letizia's historical real-only SigLIP used category positive weights, whereas her sequential run was
  unweighted. This EfficientNet workflow is unweighted throughout.
* The test is one fixed set of 500 images; rare categories have very few positives, so per-category
  scores are uncertain.
''')

# ================================================================================================
nb0 = [
md('''
# EfficientNet-B0 aligned workflow — 00 · Setup and verification

**Purpose.** Verify everything the aligned EfficientNet experiments depend on *before* any long run:
GPU, shared protocol packages, preprocessing, architecture, loss, metrics, frozen BatchNorm,
checkpoint save/restore and a short timing smoke test. **This notebook never trains a model and never
touches the real test partition.** It is safe to *Run All*.

**Workflow and notebooks (run in this order).**

| Notebook | What it does | Expensive? |
|---|---|---|
| `00_setup_and_verification.ipynb` (this) | checks + local image cache | cache build ≈ minutes, once |
| `01_C_sequential.ipynb` | C: ImageNet → synthetic 10k → real 1,708 | **yes** (only with `RUN_TRAINING = True`) |
| `02_B_real_only.ipynb` | B: ImageNet → real 1,708 | **yes** (only with `RUN_TRAINING = True`) |
| `03_A_synthetic_only.ipynb` | A: C's selected synthetic checkpoint on the real test | no training |
| `04_comparison.ipynb` | compact A/B/C table + exports | no |

Order: **C → B → A**. A is *derived* from C (no extra synthetic-only training).

**Kernel.** Use **EfficientNet aligned (TF GPU)**. The default `micromamba-base-py` TensorFlow cannot load
CUDA on this VM (that is why the historical notebooks forced CPU). The new kernel is a separate venv
(`~/.venvs/effnet-aligned-tf`, TensorFlow 2.21 + CUDA 12 wheels) whose kernel spec puts those CUDA 12
libraries ahead of the system CUDA 13 in `/usr/local/cuda`.

**Where things live.**
* code: `efficientnet_aligned/effnet_aligned/` (one shared module for loading, training, evaluation)
* configuration: `efficientnet_aligned/configs/aligned_v1.json` (all settings; no scattered constants)
* protocol packages (unchanged copies): `efficientnet_aligned/protocol/`
* runs: `efficientnet_aligned/runs/v1_seed42/{sequential,real_only,synthetic_only,comparison}/`
* local image cache: `/home/jupyter/efficientnet_aligned_cache/` (not in Git, not backed up)
* cloud backup: `gs://charts_models/efficientnet_b0/shared_protocol/v1_seed42/` (verified by MD5)

Historical notebooks (`Efficient_net.ipynb`, `efficient_net_restructured_data.ipynb`,
`EfficientNet_Mixed_data.ipynb`, `eval_efficientnet_b0_issues.ipynb`, `Chart_detector_model.ipynb`) and all
their outputs/models are left untouched; see section 11.
'''),
md('## 1 · Setup\n\n**What the cell does.** Imports the shared module and prints the device TensorFlow will use.\n**Expected output.** A GPU list containing `Tesla P4` (≈7.5 GB). **Runtime:** a few seconds.'),
SETUP,
md('''
## 2 · Protocol validation

**Data sources and exact splits.**
* Synthetic training: `protocol/siglip_shared_10k_protocol/.../synthetic_train_10k.jsonl` — 10,000 images
  (6,116 misleading / 3,884 clean, all 12 categories, original synthetic `train` partition only).
  Expected SHA-256 `89d9310c…3bcf`. The package's own `select_synthetic.py` is re-run against this VM's
  `misviz_synth.json` and must regenerate the identical file.
* Synthetic validation: the **original** synthetic `val` partition, all 1,858 images, original order
  (not taken from the 10k; no synthetic test/dev images anywhere).
* Real: `protocol/siglip_shared_real_protocol/.../real_manifest.jsonl` via Letizia's official
  `load_real_protocol.py` — train 1,708 / validation 395 / test 500. `real/validation/34` is excluded by
  the package (by original ID). The shared split redistributes original real train/test images:
  an ID such as `real/train/0` can belong to the shared **test**.

**What the cell does.** Loads both packages and runs every integrity check (hashes, sizes, composition,
unique IDs, disjointness, exclusion, annotation alignment with the original data, label order, official
loader targets == our targets). Any failure raises immediately. **Runtime:** ≈ 1 minute.
'''),
code('''
ws = Workspace(CONFIG, backup=False, log=log)
summary = ws.protocol.summary()
print(f"{summary['checks_passed']}/{summary['checks_total']} protocol checks passed")
display(pd.DataFrame(summary["splits"]).T)
display(pd.DataFrame(ws.protocol.checks).T)
'''),
md('''
**Interpretation.** All checks must pass. The ID/target hashes printed above are the identities that
every checkpoint, cache and prediction file is tied to.

## 3 · Data distributions

**What the cell does.** Counts images, misleading/clean, multilabel images and per-category support for
each ordered partition. Synthetic training images carry at most one issue each, whereas real images can
carry several — the model is still multilabel (12 independent sigmoids, not a softmax).
'''),
code('''
dist = ws.protocol.category_table()
display(dist.T)
ax = dist[ws.protocol.categories].T.plot.bar(figsize=(13, 4), logy=True)
ax.set_ylabel("images with the category (log scale)"); ax.set_title("Category support per partition"); plt.tight_layout(); plt.show()
'''),
md('''
## 4 · Local image cache and preprocessing

**Preprocessing (identical for train, validation, test and any export).** Alpha-composite onto white →
`ImageOps.pad` to 224×224 (LANCZOS, white, centred; aspect ratio preserved) → uint8 RGB 0–255.
Keras EfficientNet-B0 includes its own rescaling/normalisation, so pixels are **not** divided by 255 and
no extra `preprocess_input` is applied. This is exactly `chart_check.preprocessing.prepare_image`.

**Cache.** Decoded images are cached once on local VM disk, keyed by ordered membership + preprocessing
identity; a mismatching cache is refused, never reused. The real **test** cache is only built at final
evaluation time.

**Switch.** `BUILD_CACHE = True` builds missing caches (≈5–10 min the first time; reused afterwards).
'''),
code('''
BUILD_CACHE = True   # only decodes/preprocesses images (no training); real test excluded here
for name in ["synthetic_train", "synthetic_validation", "real_train", "real_validation"]:
    t = time.time(); a = ws.images(name, build_cache=BUILD_CACHE); print(f"{name:22s} {a.shape} {time.time()-t:.1f}s")
'''),
md('**Preprocessing parity check** on a synthetic, non-square, partly transparent image, plus a few real cached examples.'),
code('''
from effnet_aligned import checks
res = checks.preprocessing_checks()
display(pd.DataFrame(res))
from PIL import Image
from effnet_aligned.preprocessing import prepare_image
demo = Image.new("RGBA", (400, 160), (0, 0, 0, 0))
for x in range(100, 300):
    for y in range(40, 120): demo.putpixel((x, y), (200, 30, 30, 255))
fig, axs = plt.subplots(1, 5, figsize=(15, 3))
axs[0].imshow(demo); axs[0].set_title("input 400x160, transparent")
axs[1].imshow(prepare_image(demo)); axs[1].set_title("prepared 224x224")
rv = ws.images("real_validation")
for k, i in enumerate([0, 1, 2]):
    axs[2 + k].imshow(rv[i]); axs[2 + k].set_title(ws.protocol["real_validation"].ids[i], fontsize=8)
for a in axs: a.axis("off")
plt.show()
'''),
md('''
## 5 · Model architecture and parameter counts

`EfficientNetB0(include_top=False, weights="imagenet")` → global average pooling → dropout 0.2 →
`Dense(1)` binary logit + `Dense(12)` category logits → **13 raw logits**. Sigmoid is applied only at
evaluation; the loss works on logits (no double sigmoid).

The backbone always runs in inference mode (wrapper `backbone_inference_mode`): every BatchNorm layer is
frozen (γ/β and moving statistics) and EfficientNet's internal stochastic-depth dropout is off, so
"frozen" layers really are fixed. Phases:
* **head warm-up** — heads only (Adam 1e-3). Uses cached pooled features of the frozen ImageNet backbone
  (exactly equivalent, because the backbone is fixed and deterministic).
* **partial fine-tuning** — block groups 6 (`block6a`–`block6d`) and 7 (`block7a`) plus the final 1×1
  `top_conv`, non-BN layers only, plus the heads (Adam 1e-5, a single learning rate for all trainable
  parameters — no differential rates). Uses images, never cached features.

**What the cell does.** Builds a *disposable* model and prints counts computed from the actual model,
and the exact unfrozen layer names.
'''),
code('''
from effnet_aligned.model import build_model, set_phase
m, _, _ = build_model(weights="imagenet", seed=0)      # disposable
arch = {k: set_phase(m, k) for k in ["head_warmup", "partial_finetune"]}
display(pd.DataFrame({k: {x: v[x] for x in ["total_params", "trainable_params", "non_trainable_params",
     "frozen_params_excluding_bn_moving_stats", "bn_moving_statistics_values", "bn_layers", "bn_trainable_layers",
     "backbone_trainable_block_groups", "output_shape"]} for k, v in arch.items()}))
print("Unfrozen backbone layers in partial fine-tuning:")
print(arch["partial_finetune"]["backbone_trainable_layer_names"])
del m
'''),
md('''
## 6 · Objective checks

`total = binary BCE (mean over all images) + conditional category BCE (mean over 12 categories, then over
ground-truth misleading images only)`; coefficients 1.0/1.0; no class or positive weights; an all-clean batch
contributes 0. Controlled checks only — no training epoch.
'''),
code('display(pd.DataFrame(checks.loss_checks()))'),
md('''
## 7 · Metric checks

Small hand-built cases with known answers: a binary miss, two-label images, an all-tied score row, an
empty two-label subset (must be *unavailable*, not 0), non-probability input rejection.
Definitions follow `results/cnn_from_scratch_sequential/evaluation_addendum/definitions.md`.
'''),
code('display(pd.DataFrame(checks.metric_checks()))'),
md('''
## 8 · Frozen BatchNorm, trainability, save/restore (disposable model)

One optimiser step per phase on random inputs: BN statistics and γ/β must be unchanged, heads must change,
only the declared backbone layers may change, gradients finite; weights and optimiser state must round-trip.
**Runtime:** ≈ 1 minute.
'''),
code('''
model_res, _ = checks.model_checks()
display(pd.DataFrame(model_res))
'''),
md('''
## 9 · Smoke test and measured timing

A few forward/backward steps on real validation images and an ordered validation pass, on a disposable
model (the official runs build their own fresh ImageNet model, and their first phase asserts the backbone
equals the original ImageNet weights). The estimate below is **approximate**, extrapolated from these
measured steps; real epochs also include validation and checkpoint writes.
'''),
code('''
smoke_res, timing, _m = checks.smoke_and_timing(ws)
display(pd.DataFrame(smoke_res)); del _m
per_img = timing["partial_finetune_train_seconds_per_image"]; inf = timing["inference_seconds_per_image"]
est = pd.DataFrame([
  {"phase": "synthetic head warm-up (cached features; + one-off feature pass)", "epoch_min": timing["head_warmup_seconds_per_epoch_10k_features"]/60,
   "one_off_feature_pass_min": (10000 + 1858)*inf/60},
  {"phase": "synthetic adaptation (10,000 + 1,858 val)", "epoch_min": (10000*per_img + 1858*inf)/60},
  {"phase": "real head warm-up (cached features; + one-off feature pass)", "epoch_min": timing["head_warmup_seconds_per_epoch_10k_features"]*1708/10000/60,
   "one_off_feature_pass_min": (1708 + 395)*inf/60},
  {"phase": "real adaptation (1,708 + 395 val)", "epoch_min": (1708*per_img + 395*inf)/60}])
est["max_50_epochs_hours"] = est.epoch_min*50/60
print("measured:", {k: round(v, 4) for k, v in timing.items()}); display(est.round(2))
'''),
md('''
**Interpretation.** Multiply by the number of epochs actually run (≤50 per phase; early stopping after 20
non-improving epochs). Feature extraction for warm-up adds one inference pass over the split.

## 10 · Historical EfficientNet runs (kept as they were)

These runs are preserved with their actual settings. They are **not** re-evaluated on the shared test:
their real training data overlap the shared test (quantified below), so such a score would not be a clean
held-out comparison.

| Notebook / artifact | What it actually did |
|---|---|
| `Efficient_net.ipynb` → `models/efficientnet_b0_dual_real/` | Keras; frozen head phase + partial unfreeze; selection by `val_loss`, patience 3/6; sigmoid outputs; BCE on all images |
| `efficient_net_restructured_data.ipynb` | PyTorch; builds an adjusted split then reloads the original partitions → trains on only 131 real images; frozen phase still updates BatchNorm running statistics; `CUDA_VISIBLE_DEVICES=""` |
| `EfficientNet_Mixed_data.ipynb` → `charts_project/.../efficientnet_b0_keras_synth10k_to_real/` (deployed `misleader_model.keras`) | own stratified 10k synthetic sample + own 1,500 synthetic val (not the shared 10k / 1,858); real test = first 500 of the original test shuffled with seed 42 (≠ shared test); `val_loss` selection, 10 epochs, patience 3/4; category BCE on all images; stretch resize without white compositing; CPU-only |
| `eval_efficientnet_b0_issues.ipynb` | evaluation of the above on its own 500-image test |

**What the cell does.** Recomputes the historical adjusted split's membership (metadata only, no image
decoding) and counts how many shared-test images it used for training.
'''),
code('''
from datasets import load_from_disk
raw = load_from_disk(ws.cfg["paths"]["real_hf_dataset"])
n_test = len(raw["test"])
perm = raw["test"].select_columns(["misleader"]).add_column("orig_idx", list(range(n_test))).shuffle(seed=42)["orig_idx"]
old_test = {f"real/test/{i}" for i in perm[:500]}
old_train = {f"real/train/{i}" for i in range(len(raw["train"]))} | {f"real/test/{i}" for i in perm[500:]}
shared_test = set(ws.protocol["real_test"].ids)
print(f"historical adjusted test vs shared test: {len(old_test & shared_test)} of 500 images in common")
print(f"shared-test images used for TRAINING by the historical adjusted split: {len(old_train & shared_test)} of 500")
'''),
md('''
**Interpretation.** A non-trivial overlap means historical checkpoints cannot be scored on the shared test
and called held-out. The deployed model is unchanged by this workflow.

## 11 · Verification summary

**What the cell does.** Writes `verification/verification_report.json` (small JSON; no weights).
'''),
code('''
out = WORKSPACE / "verification"; out.mkdir(exist_ok=True)
report = {"protocol": summary, "loss_checks": checks.loss_checks(), "metric_checks": checks.metric_checks(),
          "preprocessing_checks": checks.preprocessing_checks(), "model_checks": model_res, "smoke": smoke_res,
          "timing_seconds": timing, "gpu": configure_gpu(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
(out / "verification_report.json").write_text(json.dumps(report, indent=1, default=str))
n_all = sum(len(report[k]) for k in ["loss_checks", "metric_checks", "preprocessing_checks", "model_checks", "smoke"])
print(f"All {n_all} controlled checks + {summary['checks_total']} protocol checks passed -> {out/'verification_report.json'}")
'''),
CAVEATS,
]
save("00_setup_and_verification.ipynb", nb0)

# ================================================================================================
def exp_nb(letter, title, intro, run_call, phases_dirname, phase_names, val_eval_note):
    return [
md(f'''
# EfficientNet-B0 aligned workflow — {title}

{intro}

**Switches (safe defaults).** With the defaults, *Run All* only restores completed phases and shows their
results. It never trains, never writes checkpoints and never touches the test set.
* `RUN_TRAINING` — `True` trains missing phases and resumes interrupted ones (completed phases are only
  restored, never retrained or overwritten).
* `RUN_TEST_EVALUATION` — `True` evaluates the final selected checkpoint on the 500-image real test.
  Only allowed after every phase is COMPLETE (checkpoint selection finished). Never use test results to
  change settings or choose another checkpoint.
* `BUILD_CACHE` — build a missing local image cache.

For long runs prefer the terminal (survives a closed browser):
```
cd /home/jupyter/efficientnet_aligned && source effnet_aligned/gpu_env.sh
nohup ~/.venvs/effnet-aligned-tf/bin/python -m effnet_aligned --experiment {letter} --run-training > runs/train_{letter}.out 2>&1 &
tail -f runs/train_{letter}.out
```
Re-running the same command (or this notebook with `RUN_TRAINING = True`) resumes from `latest.*`.
'''),
md('## 1 · Setup'), SETUP,
code('''
RUN_TRAINING = False
RUN_TEST_EVALUATION = False
BUILD_CACHE = False
'''),
md('## 2 · Protocol and configuration\n\nRe-verifies the protocol (≈1 min) and shows the exact configuration used.'),
code(f'''
ws = Workspace(CONFIG, backup=True, log=log)
print(ws.protocol.summary()["checks_passed"], "protocol checks passed")
cfg = ws.cfg
print(json.dumps(cfg["experiments"][{"'C_sequential'" if letter == "C" else "'B_real_only'"}], indent=1))
print(json.dumps(cfg["training"], indent=1))
print("run folder:", ws.run_dir)
print("status:", json.dumps(ws.status("{letter}"), indent=1))
'''),
md(f'''
## 3 · Training (guarded) / restoration

**What the cell does.** For each phase in order: if COMPLETE → restore its selected weights (hash-checked);
else, only if `RUN_TRAINING`, train it (or resume it). Every phase prints one line per epoch with the
validation binary macro-F1 used for selection, the best epoch so far and the early-stopping counter.

**Expected outputs.** `runs/v1_seed42/{phases_dirname}/<phase>/` containing `best_primary.weights.h5`
(primary, validation binary macro-F1), `best_category.weights.h5` (secondary), `latest.weights.h5` +
`latest_optimizer.npz` + `latest_state.json` (resumable), `history.csv`, `epochs/*.json`,
`phase_info.json`, `COMPLETE.json`. Backups go to `gs://charts_models/efficientnet_b0/shared_protocol/v1_seed42/`
and count as backed up only once `backup_manifest.json` marks them verified.

**Indicative runtime.** See notebook 00 section 9 (measured on this GPU).
'''),
code(f'''
if ws.is_complete("{letter}") or RUN_TRAINING:
    model, phase_results = ws.{run_call}(run_training=RUN_TRAINING, build_cache=BUILD_CACHE)
else:
    phase_results = None
    print("Not all phases are COMPLETE and RUN_TRAINING is False: nothing was trained or written.")
    print(json.dumps(ws.status("{letter}"), indent=1))
'''),
md('''
## 4 · Stage results (validation only)

**What the cells do.** Per phase: selected epoch, score, epochs run, stop reason, parameter counts,
trainable layers and initialisation source; then learning curves across phases.
'''),
code(f'''
if phase_results:
    rows = []
    for name, i in phase_results.items():
        a = i["architecture"]
        rows.append({{"phase": name, "selected_epoch": i["best_epoch"], "val_binary_macro_f1": i["best_score"],
                     "secondary_cat_epoch": i["best_category_epoch"], "secondary_val_cat_macro_f1": i["best_category_score"],
                     "epochs_run": i["epochs_completed"], "stop": i["stop_reason"], "minutes": round(i["wall_seconds"]/60, 1),
                     "trainable_params": a["trainable_params"], "total_params": a["total_params"],
                     "unfrozen": ", ".join(a["backbone_trainable_block_groups"]) or "heads only",
                     "init": i["init_source"]["type"], "init_sha256": i["init_source"].get("sha256", "")[:12]}})
    display(pd.DataFrame(rows))
    from effnet_aligned.evaluation import plot_learning_curves
    plot_learning_curves({{n: ws.run_dir / "{phases_dirname}" / n for n in {phase_names}}}); plt.show()
'''),
md(f'''
**Interpretation.** {val_eval_note}

## 5 · Validation report of the final selected checkpoint

Full metric report on the stage's own validation split (the split that selected the checkpoint, so it is
optimistic; it is not a held-out estimate).
'''),
code(f'''
if phase_results:
    reports, info = ws.evaluate("{letter}", run_test=False, build_cache=BUILD_CACHE)
    rv = reports["real_validation"]
    display(pd.DataFrame([{{k: rv["binary"][k] for k in ["accuracy","balanced_accuracy","macro_f1","roc_auc","average_precision","precision","recall","negative_f1"]}}]))
'''),
md('''
## 6 · Real test evaluation (guarded)

Runs only with `RUN_TEST_EVALUATION = True` and only after selection is complete. Writes ordered
predictions (`predictions_real_test.npz`: IDs, targets, logits, probabilities, checkpoint SHA-256),
`metrics_real_test.json`, `per_category_real_test.csv`, `ranking_real_test.csv` and the 12-category analysis.
'''),
code(f'''
test_rep = None
if phase_results and RUN_TEST_EVALUATION:
    reports, info = ws.evaluate("{letter}", run_test=True, build_cache=True)
    test_rep, ca = reports["real_test"], reports["category_analysis"]
    b = test_rep["binary"]
    display(pd.DataFrame([{{k: b[k] for k in ["accuracy","balanced_accuracy","precision","recall","positive_f1","negative_f1",
        "macro_precision","macro_recall","macro_f1","roc_auc","average_precision","mcc","brier"]}}]).T.rename(columns={{0: "real test"}}))
    from effnet_aligned.evaluation import plot_confusion
    plot_confusion(test_rep, "{title} — real test (threshold 0.5)"); plt.show()
else:
    print("Test evaluation not run (RUN_TEST_EVALUATION is False or training is incomplete).")
'''),
md('''
## 7 · Twelve-category analysis (primary checkpoint, real test)

* **Conditional** = all genuinely misleading test images, whatever the binary prediction (category head
  quality). **Pipeline** = all images, categories suppressed when the binary prediction is negative.
* Ranking metrics use raw category scores (stable sort, ties in label order). Hit@1 denominator = all
  misleading images; Hit@2-any / Both@2 / Recall@2 = images with exactly two true categories. Pipeline
  versions keep the same denominators and count binary misses as failures.
* The conditional head was trained only on misleading images, so its raw scores on clean images are
  diagnostics, not issue probabilities.
'''),
code('''
if test_rep is not None:
    cc, pc = test_rep["categories_conditional"], test_rep["categories_pipeline"]
    display(pd.DataFrame({v: {k: d[k] for k in ["images","macro_precision","macro_recall","macro_f1","micro_precision","micro_recall","micro_f1",
        "weighted_f1","exact_match_accuracy","hamming_loss","macro_AP","AP_evaluable_categories","macro_ROC_AUC","ROC_AUC_evaluable_categories"]}
        for v, d in [("conditional", cc), ("pipeline", pc)]}))
    display(pd.DataFrame([{"view": v.replace("ranking_", ""), **r} for v in ("ranking_conditional", "ranking_pipeline") for r in test_rep[v]]))
    display(ca["per_category"].round(3))
    from effnet_aligned.evaluation import plot_category_f1
    plot_category_f1(ca["per_category"], "Conditional per-category F1 and support (real test)"); plt.show()
    print("never predicted at 0.5:", ca["never_predicted"]); print("zero recall/F1:", ca["zero_recall_or_f1"])
    print("prediction concentration:", ca["concentration"])
    display(pd.Series(ca["failure_taxonomy"], name="misleading test images"))
    display(pd.DataFrame(ca["single_vs_multi_label"]).T)
    print("reproducible examples (sorted IDs):", json.dumps(ca["examples"], indent=1))
    print(ca["rarity_note"])
'''),
md('''
**Interpretation guidance.** Separate (a) failure to detect misleadingness (binary miss), (b) correct
detection with the wrong top category, (c) correct ranking but scores below 0.5, and (d) partial recovery
of multilabel sets. Do not attribute poor categories to rarity from a correlation across 12 categories,
and do not tune thresholds or switch checkpoints using these test numbers.

**Examples.** The IDs above can be viewed with `ws.images("real_test")[ws.protocol["real_test"].ids.index(ID)]`.
'''),
CAVEATS,
    ]


save("01_C_sequential.ipynb", exp_nb("C", "01 · Experiment C — sequential synthetic → real",
'''**Purpose.** Train EfficientNet-B0 from its original ImageNet weights on the shared 10,000 synthetic
images (selection on the 1,858 original synthetic validation images only), keep that selected synthetic
checkpoint permanently, then continue from it — heads **and** adapted backbone — on the 1,708 shared real
training images (selection on the 395 real validation images only). Evaluate once on the fixed 500-image
real test after all selection is finished.

| Phase | Data | Selection | Trainable | Init |
|---|---|---|---|---|
| `synthetic_head_warmup` | 10k synthetic (cached frozen features) | synthetic val | heads (Adam 1e-3) | ImageNet + fresh heads |
| `synthetic_adaptation` | 10k synthetic images | synthetic val | block6, block7, top_conv + heads (Adam 1e-5) | warm-up best |
| `real_adaptation` | 1,708 real images | real val | same as above (Adam 1e-5) | **synthetic_adaptation best** |

The synthetic stage's two phases are parts of one experiment, not different data strategies. The primary
synthetic checkpoint (`synthetic_adaptation/best_primary.weights.h5`) is what experiment A evaluates.''',
"run_C", "sequential", ["synthetic_head_warmup", "synthetic_adaptation", "real_adaptation"],
"Stage 1 scores are on synthetic validation; stage 2 scores are on real validation. They are different "
"domains and must not be compared as if they were the same quantity. The `real_adaptation` init SHA-256 "
"equals the synthetic-adaptation selected checkpoint."))

save("02_B_real_only.ipynb", exp_nb("B", "02 · Experiment B — real-only",
'''**Purpose.** A fresh EfficientNet-B0 from the original ImageNet weights with fresh heads, trained only on
the 1,708 shared real training images, selected only on the 395 real validation images, evaluated on the
same 500-image real test. It never loads any synthetic or sequential checkpoint (the first phase asserts the
backbone equals the original ImageNet weights).

| Phase | Data | Selection | Trainable | Init |
|---|---|---|---|---|
| `head_warmup` | 1,708 real (cached frozen features) | real val | heads (Adam 1e-3) | ImageNet + fresh heads |
| `real_adaptation` | 1,708 real images | real val | block6, block7, top_conv + heads (Adam 1e-5) | warm-up best |

Architecture, preprocessing, objective and the real-adaptation layer policy are the same as C's. B and C
differ in their preceding training history: C's real stage starts from synthetic-adapted weights, B's from
ImageNet plus a real head warm-up.''',
"run_B", "real_only", ["head_warmup", "real_adaptation"],
"All scores here are on real validation."))

# ================================================================================================
nb3 = [
md('''
# EfficientNet-B0 aligned workflow — 03 · Experiment A — synthetic-only (derived from C)

**Purpose.** Evaluate C's **primary** synthetic-stage checkpoint — `sequential/synthetic_adaptation/best_primary.weights.h5`,
selected by synthetic-validation binary macro-F1 — on the same 500 real test images.

* No training, no real data in training, no real-validation-based selection, no new synthetic subset.
* The checkpoint is fixed before looking at any test number; real test results are never used to choose
  between synthetic checkpoints.
* The synthetic stage's category-selected checkpoint can be reported **separately** as a secondary
  analysis (switch below); it never replaces the primary row.

Requires C's synthetic stage to be COMPLETE (notebook 01). Real-stage completion is not required for A.
'''),
md('## 1 · Setup'), SETUP,
code('''
RUN_TEST_EVALUATION = False      # True -> evaluate the fixed primary synthetic checkpoint on the real test
REPORT_SECONDARY = False         # True -> ALSO evaluate the category-selected synthetic checkpoint (secondary table)
'''),
code('''
ws = Workspace(CONFIG, backup=True, log=log)
st = ws.status("C"); print(json.dumps(st, indent=1))
ready = st["synthetic_head_warmup"].startswith("COMPLETE") and st["synthetic_adaptation"].startswith("COMPLETE")
if ready:
    info = json.loads((ws.run_dir / "sequential/synthetic_adaptation/COMPLETE.json").read_text())
    print("A uses:", ws.run_dir / "sequential/synthetic_adaptation/best_primary.weights.h5", info["best_primary_sha256"][:16],
          "| selected epoch", info["best_epoch"], "| synthetic val binary macro-F1", round(info["best_score"], 4))
'''),
md('## 2 · Synthetic-validation report (the split that selected the checkpoint)'),
code('''
if ready:
    reports, info = ws.evaluate("A", run_test=False, build_cache=False)
    sv = reports["synthetic_validation"]
    display(pd.DataFrame([{k: sv["binary"][k] for k in ["accuracy","balanced_accuracy","macro_f1","roc_auc"]} |
                          {"cat_conditional_macro_f1": sv["categories_conditional"]["macro_f1"]}]))
'''),
md('## 3 · Real test evaluation (guarded) and category analysis'),
code('''
if ready and RUN_TEST_EVALUATION:
    reports, info = ws.evaluate("A", run_test=True, build_cache=True)
    test_rep, ca = reports["real_test"], reports["category_analysis"]
    display(pd.DataFrame([test_rep["binary"]]).T.rename(columns={0: "A real test"}))
    display(pd.DataFrame([{"view": v.replace("ranking_", ""), **r} for v in ("ranking_conditional", "ranking_pipeline") for r in test_rep[v]]))
    display(ca["per_category"].round(3))
    from effnet_aligned.evaluation import plot_category_f1, plot_confusion
    plot_confusion(test_rep, "A synthetic-only — real test"); plot_category_f1(ca["per_category"], "A: conditional per-category F1 (real test)"); plt.show()
    print("never predicted:", ca["never_predicted"]); display(pd.Series(ca["failure_taxonomy"]))
else:
    print("Not run.")
'''),
md('''
## 4 · Secondary analysis: category-selected synthetic checkpoint (reported separately)

Selected on synthetic validation by conditional category macro-F1. It is **not** the A model; its numbers
go to `synthetic_only/evaluation_SECONDARY_category_selected/` and never into the primary comparison row.
'''),
code('''
if ready and RUN_TEST_EVALUATION and REPORT_SECONDARY:
    sec, _ = ws.evaluate("A", run_test=True, build_cache=True, checkpoint_kind="secondary")
    s = sec["real_test"]
    display(pd.DataFrame([{"binary_macro_f1": s["binary"]["macro_f1"], "cat_conditional_macro_f1": s["categories_conditional"]["macro_f1"],
                           "cat_conditional_micro_f1": s["categories_conditional"]["micro_f1"]}], index=["SECONDARY (category-selected)"]))
'''),
md('''
**Interpretation.** A measures synthetic-to-real transfer without any real adaptation. The synthetic
training annotations have at most one issue per image, so multilabel real images are a distribution shift
for the category head as well as for the binary head.
'''),
CAVEATS,
]
save("03_A_synthetic_only.ipynb", nb3)

# ================================================================================================
nb4 = [
md('''
# EfficientNet-B0 aligned workflow — 04 · A / B / C comparison

**Purpose.** One compact table of the three EfficientNet experiments on the identical 500-image real test,
using only the **primary** checkpoints (validation binary macro-F1 selection). Secondary category-selected
results are never mixed in. The chart/not-chart detector is a separate model and is not part of this table.

**Exports** (`runs/v1_seed42/comparison/`): `abc_comparison.csv/.json`, `per_category_all.csv`,
`ranking_all.csv`, the three ordered prediction files are referenced by path + SHA-256, and figures.
'''),
md('## 1 · Setup'), SETUP,
code('''
ws = Workspace(CONFIG, backup=True, log=log)
from effnet_aligned.comparison import build
table, missing = build(ws.run_dir, ws.protocol["real_test"].identity())
if missing: print("Not yet evaluated on the real test:", missing)
display(table.T)
'''),
code('''
if len(table):
    out = ws.run_dir / "comparison"; out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "abc_comparison.csv", index=False)
    (out / "abc_comparison.json").write_text(table.to_json(orient="records", indent=1))
    per, rk = [], []
    for name, ev in [("A", "synthetic_only/evaluation"), ("B", "real_only/evaluation"), ("C", "sequential/evaluation")]:
        p = ws.run_dir / ev
        if (p / "per_category_real_test.csv").exists():
            per.append(pd.read_csv(p / "per_category_real_test.csv").assign(experiment=name))
            rk.append(pd.read_csv(p / "ranking_real_test.csv").assign(experiment=name))
    pd.concat(per).to_csv(out / "per_category_all.csv", index=False); pd.concat(rk).to_csv(out / "ranking_all.csv", index=False)
    pc = pd.concat(per); pc = pc[pc.view == "conditional"].pivot(index="category", columns="experiment", values="f1")
    ax = pc.plot.bar(figsize=(12, 4)); ax.set_ylabel("conditional F1 (threshold 0.5)"); ax.set_title("Per-category F1 on the shared real test")
    plt.tight_layout(); plt.savefig(out / "per_category_f1.png", dpi=120); plt.show()
    for f in out.glob("*"): ws.backup.enqueue(f)
    ws.backup.wait(timeout=300)
    print("exported to", out)
'''),
CAVEATS,
]
save("04_comparison.ipynb", nb4)
print("built", sorted(p.name for p in OUT.iterdir()))
