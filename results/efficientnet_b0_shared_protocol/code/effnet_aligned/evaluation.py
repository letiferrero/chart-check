"""Ordered predictions, metric reports, 12-category analysis and figures.

Predictions are cached only with a full identity (checkpoint SHA-256, ordered IDs, targets, category
order, preprocessing). A cache whose identity differs is never reused -- row count is not enough.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .preprocessing import preprocessing_identity
from .storage import atomic_save_npz, atomic_write_json, sha256_file
from .train import predict_logits


def prediction_identity(checkpoint, split, categories) -> dict:
    return {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint), "split": split.identity(),
            "categories": list(categories), "preprocessing": preprocessing_identity()}


def predict_split(model, checkpoint, split, images, out_dir, categories, log=print) -> dict:
    """Load `checkpoint` into `model`, predict `split` in order, save npz + identity. Reuse only on identical identity."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    npz, idf = out_dir / f"predictions_{split.name}.npz", out_dir / f"predictions_{split.name}.identity.json"
    ident = prediction_identity(checkpoint, split, categories)
    if npz.exists() and idf.exists():
        saved = json.loads(idf.read_text())
        if saved["identity"] == ident and sha256_file(npz) == saved["npz_sha256"]:
            with np.load(npz, allow_pickle=False) as z:
                assert list(z["image_ids"]) == split.ids and np.array_equal(z["targets"], split.targets)
                log(f"[predict] reuse verified predictions {npz.name}")
                return {k: z[k] for k in z.files}
        raise RuntimeError(f"{npz} exists with a different identity; refusing to overwrite. Use a new output folder.")
    model.load_weights(str(checkpoint))
    logits = predict_logits(model, images)
    probs = M.sigmoid(logits)
    arrays = dict(image_ids=np.array(split.ids), targets=split.targets.astype(np.float32), logits=logits.astype(np.float64),
                  probabilities=probs, categories=np.array(categories),
                  binary_predictions=probs[:, 0] >= M.THRESHOLD, category_predictions=probs[:, 1:] >= M.THRESHOLD)
    digest = atomic_save_npz(npz, **arrays)
    atomic_write_json(idf, {"identity": ident, "npz_sha256": digest})
    log(f"[predict] {split.name}: {len(split)} ordered predictions from {Path(checkpoint).name} ({ident['checkpoint_sha256'][:12]})")
    return arrays


def write_report(pred: dict, out_dir, label: str, categories) -> dict:
    out_dir = Path(out_dir)
    rep = M.evaluate(pred["targets"], pred["probabilities"], categories)
    rep["label"] = label
    atomic_write_json(out_dir / f"metrics_{label}.json", rep)
    per = []
    for view in ("categories_conditional", "categories_pipeline"):
        for r in rep[view]["per_category"]:
            per.append({"view": view.replace("categories_", ""), **r})
    pd.DataFrame(per).to_csv(out_dir / f"per_category_{label}.csv", index=False)
    rk = [{"view": v.replace("ranking_", ""), **r} for v in ("ranking_conditional", "ranking_pipeline") for r in rep[v]]
    pd.DataFrame(rk).to_csv(out_dir / f"ranking_{label}.csv", index=False)
    return rep


def category_analysis(pred: dict, rep: dict, categories, n_examples: int = 6) -> dict:
    """Detailed 12-category diagnostics for ONE selected primary checkpoint (no tuning on these numbers)."""
    y = pred["targets"] > 0.5
    p = pred["probabilities"]
    pos = y[:, 0]
    truth = y[:, 1:]
    bpred = p[:, 0] >= M.THRESHOLD
    cpred = p[:, 1:] >= M.THRESHOLD
    ids = np.asarray(pred["image_ids"])
    cond = pd.DataFrame(rep["categories_conditional"]["per_category"]).set_index("category")
    pipe = pd.DataFrame(rep["categories_pipeline"]["per_category"]).set_index("category")
    table = cond[["support", "predicted_positives", "true_positives", "precision", "recall", "f1", "AP", "ROC_AUC"]].copy()
    table["pipeline_precision"], table["pipeline_recall"], table["pipeline_f1"] = pipe["precision"], pipe["recall"], pipe["f1"]
    never = table.index[table["predicted_positives"] == 0].tolist()
    zero = table.index[(table["recall"] == 0) | (table["f1"] == 0)].tolist()
    pp = table["predicted_positives"].sort_values(ascending=False)
    total_pp = int(pp.sum())
    concentration = {"total_predicted_category_positives_conditional": total_pp,
                     "top3_categories": pp.index[:3].tolist(),
                     "top3_share": (float(pp.iloc[:3].sum() / total_pp) if total_pp else None),
                     "categories_receiving_any_prediction": int((pp > 0).sum())}
    # failure taxonomy over ground-truth misleading images
    rank = np.argsort(-p[:, 1:], axis=1, kind="stable")
    top1_true = truth[np.arange(len(y)), rank[:, 0]]
    any_true_above = (cpred & truth).any(axis=1)
    exact = (cpred == truth).all(axis=1)
    nlab = truth.sum(axis=1)
    tax = {}
    m = pos
    tax["binary_miss (failed to detect misleadingness)"] = int((m & ~bpred).sum())
    det = m & bpred
    tax["detected, wrong top-1 category (ranking error)"] = int((det & ~top1_true).sum())
    tax["detected, correct top-1 but no true category >= 0.5 (below threshold)"] = int((det & top1_true & ~any_true_above).sum())
    all_true_above = (cpred | ~truth).all(axis=1)          # every true label predicted >= 0.5
    tax["detected, multilabel partially recovered at 0.5"] = int((det & (nlab >= 2) & any_true_above & ~all_true_above).sum())
    tax["detected, exact category set"] = int((det & exact).sum())
    tax["eligible_misleading_images"] = int(m.sum())
    single, multi = pos & (nlab == 1), pos & (nlab >= 2)
    def sub(mask):
        if not mask.any():
            return None
        return {"images": int(mask.sum()), "hit1": float(top1_true[mask].mean()), "exact_match": float(exact[mask].mean()),
                "binary_recall": float(bpred[mask].mean())}
    diag = {"single_label": sub(single), "multi_label": sub(multi)}
    pick = lambda mask: sorted(ids[mask].tolist())[:n_examples]          # reproducible: sorted IDs
    examples = {"false_positive_binary": pick(~pos & bpred), "false_negative_binary": pick(pos & ~bpred),
                "detected_wrong_top1": pick(det & ~top1_true)}
    return {"per_category": table.reset_index(), "never_predicted": never, "zero_recall_or_f1": zero,
            "concentration": concentration, "failure_taxonomy": tax, "single_vs_multi_label": diag, "examples": examples,
            "rarity_note": ("12 categories are too few to attribute poor performance to rarity from a correlation; "
                            "rare categories have wide uncertainty (few positives) and AP/AUC can be unavailable.")}


def plot_learning_curves(phase_dirs: dict, ax=None):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    offset = 0
    for name, d in phase_dirs.items():
        f = Path(d) / "history.csv"
        if not f.exists():
            continue
        h = pd.read_csv(f)
        e = h["epoch"] + offset
        tr = h.dropna(subset=["train_binary_bce"]) if "train_binary_bce" in h else h.iloc[0:0]
        axes[0].plot(tr["epoch"] + offset, tr["train_binary_bce"] + tr["train_category_bce_conditional"], label=f"{name} train")
        if "val_binary_bce" in h:
            vv = h.dropna(subset=["val_binary_bce"])
            axes[0].plot(vv["epoch"] + offset, vv["val_binary_bce"] + vv["val_category_bce_conditional"], "--", label=f"{name} val")
        axes[1].plot(e, h["val_binary_macro_f1"], label=f"{name} val binary macro-F1")
        axes[1].plot(e, h["val_category_macro_f1_conditional"], ":", label=f"{name} val category macro-F1")
        offset = int(e.max())
    axes[0].set_title("Joint loss (binary + conditional category BCE)"); axes[1].set_title("Validation selection metrics")
    for a in axes:
        a.set_xlabel("cumulative epoch"); a.legend(fontsize=7); a.grid(alpha=.3)
    fig.tight_layout()
    return fig


def plot_confusion(rep: dict, title=""):
    import matplotlib.pyplot as plt
    cm = np.array(rep["binary"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    ax.set_xticks([0, 1], ["clean", "misleading"]); ax.set_yticks([0, 1], ["clean", "misleading"])
    ax.set_xlabel("predicted (threshold 0.5)"); ax.set_ylabel("true"); ax.set_title(title, fontsize=9)
    fig.tight_layout()
    return fig


def plot_category_f1(table: pd.DataFrame, title=""):
    import matplotlib.pyplot as plt
    t = table.set_index("category")
    fig, ax1 = plt.subplots(figsize=(11, 4))
    x = np.arange(len(t))
    ax1.bar(x, t["f1"], color="#4C78A8", label="conditional F1 (threshold 0.5)")
    ax1.set_ylim(0, 1); ax1.set_ylabel("F1")
    ax2 = ax1.twinx()
    ax2.plot(x, t["support"], "o", color="#E45756", label="support (true positives in population)")
    ax2.set_ylabel("support")
    ax1.set_xticks(x, t.index, rotation=40, ha="right", fontsize=8)
    ax1.set_title(title, fontsize=10)
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def comparison_row(name, rep, info: dict) -> dict:
    r = {"experiment": name, **info}
    b = rep["binary"]; c = rep["categories_conditional"]; pl = rep["categories_pipeline"]
    rk = {(v, x["metric"]): x for v in ("conditional", "pipeline") for x in rep[f"ranking_{v}"]}
    fmt = lambda x: None if x["rate"] is None else f"{x['rate']:.3f} ({x['numerator']}/{x['denominator']})"
    r.update({"test_images": rep["n"], "binary_accuracy": b["accuracy"], "binary_balanced_accuracy": b["balanced_accuracy"],
              "binary_macro_f1": b["macro_f1"], "binary_roc_auc": b["roc_auc"],
              "cat_conditional_macro_f1": c["macro_f1"], "cat_conditional_micro_f1": c["micro_f1"],
              "hit1_conditional": fmt(rk[("conditional", "hit1")]), "hit1_pipeline": fmt(rk[("pipeline", "hit1")]),
              "hit2_any_two_labels": fmt(rk[("conditional", "hit2_any_two_labels")]),
              "both_at2_two_labels": fmt(rk[("conditional", "both_at2_two_labels")]),
              "cat_pipeline_macro_f1": pl["macro_f1"]})
    return r
