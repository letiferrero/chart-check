"""Read-only reporting helpers for the final A/B/C notebook (figures, tables, paired statistics).

Nothing here trains, selects or tunes: every function reads the saved predictions/metrics of the
checkpoints that were selected on validation, and the threshold stays fixed at 0.5.
Colours match the SigLIP final notebook so slides stay consistent: A grey, B teal, C pink.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M

PALETTE = {"A": "#8e9db4", "B": "#42bed3", "C": "#ec83ad"}
TAGS = ("A", "B", "C")
NAMES = {"A": "A · synthetic-only", "B": "B · real-only", "C": "C · synthetic → real"}
EVAL_DIRS = {"A": "synthetic_only/evaluation", "B": "real_only/evaluation", "C": "sequential/evaluation"}
PHASES = {"A": ("sequential", ["synthetic_head_warmup", "synthetic_adaptation"]),
          "B": ("real_only", ["head_warmup", "real_adaptation"]),
          "C": ("sequential", ["synthetic_head_warmup", "synthetic_adaptation", "real_adaptation"])}
PHASE_LABEL = {"synthetic_head_warmup": "synthetic · head warm-up (backbone frozen)",
               "synthetic_adaptation": "synthetic · partial fine-tuning (block6–7 + top_conv)",
               "head_warmup": "real · head warm-up (backbone frozen)",
               "real_adaptation": "real · partial fine-tuning (block6–7 + top_conv)"}
PHASE_DOMAIN = {"synthetic_head_warmup": "synthetic", "synthetic_adaptation": "synthetic",
                "head_warmup": "real", "real_adaptation": "real"}


import contextlib
import os
import sys


@contextlib.contextmanager
def quiet_native_stderr():
    """Silence C++-level stderr (XLA/ptxas fallback warnings on the P4) for a block; Python errors still raise."""
    sys.stderr.flush()
    saved, devnull = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2); os.close(saved); os.close(devnull)


# ---------------------------------------------------------------------------------------- loading
def eval_dir(run_dir, tag, kind="primary"):
    d = Path(run_dir) / EVAL_DIRS[tag]
    return d.with_name(d.name + "_SECONDARY_category_selected") if kind == "secondary" else d


def load_predictions(run_dir, tag, split="real_test", kind="primary") -> dict:
    """Saved ordered predictions + identity check of the evaluated checkpoint file."""
    d = eval_dir(run_dir, tag, kind)
    ident = json.loads((d / f"predictions_{split}.identity.json").read_text())
    from .storage import sha256_file
    if sha256_file(d / f"predictions_{split}.npz") != ident["npz_sha256"]:
        raise RuntimeError(f"{d}/predictions_{split}.npz does not match its recorded hash")
    with np.load(d / f"predictions_{split}.npz", allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    out["identity"] = ident["identity"]
    return out


def load_report(run_dir, tag, split="real_test", kind="primary") -> dict:
    return json.loads((eval_dir(run_dir, tag, kind) / f"metrics_{split}.json").read_text())


def selected(run_dir, tag) -> dict:
    exp, phases = PHASES[tag]
    info = json.loads((Path(run_dir) / exp / phases[-1] / "COMPLETE.json").read_text())
    ev = json.loads((eval_dir(run_dir, tag) / "evaluated_checkpoint.json").read_text())
    return {"checkpoint": ev["checkpoint"], "sha256": ev["sha256"], "phase": phases[-1],
            "selected_epoch": info["best_epoch"], "validation_binary_macro_f1": info["best_score"]}


def history(run_dir, tag) -> dict:
    exp, phases = PHASES[tag]
    out = {}
    for p in phases:
        h = pd.read_csv(Path(run_dir) / exp / p / "history.csv")
        info = json.loads((Path(run_dir) / exp / p / "COMPLETE.json").read_text())
        out[p] = (h, info)
    return out


# ---------------------------------------------------------------------------------------- tables
def headline_table(reports: dict) -> pd.DataFrame:
    rows = {}
    for tag, r in reports.items():
        b, c, p = r["binary"], r["categories_conditional"], r["categories_pipeline"]
        rk = {x["metric"]: x for x in r["ranking_conditional"]}
        rows[NAMES[tag]] = {
            "binary accuracy": b["accuracy"], "binary balanced accuracy": b["balanced_accuracy"],
            "binary macro-F1": b["macro_f1"], "binary ROC-AUC": b["roc_auc"], "binary AP": b["average_precision"],
            "precision (misleading)": b["precision"], "recall (misleading)": b["recall"], "specificity (clean)": b["specificity"],
            "MCC": b["mcc"], "Brier": b["brier"],
            "category macro-F1 (conditional)": c["macro_f1"], "category micro-F1 (conditional)": c["micro_f1"],
            "category macro-AP (conditional)": c["macro_AP"], "exact category set (conditional)": c["exact_match_accuracy"],
            "category macro-F1 (pipeline)": p["macro_f1"],
            "Hit@1": rk["hit1"]["rate"], "Hit@2-any (2-label imgs)": rk["hit2_any_two_labels"]["rate"],
            "Both@2 (2-label imgs)": rk["both_at2_two_labels"]["rate"], "Recall@2 (2-label imgs)": rk["recall_at2_two_labels"]["rate"],
        }
    return pd.DataFrame(rows)


def per_category_table(reports: dict, view="categories_conditional", value="f1") -> pd.DataFrame:
    frames = {tag: pd.DataFrame(r[view]["per_category"]).set_index("category")[value] for tag, r in reports.items()}
    t = pd.DataFrame(frames)
    first = next(iter(reports.values()))
    t.insert(0, "test support", pd.DataFrame(first[view]["per_category"]).set_index("category")["support"])
    return t


# ---------------------------------------------------------------------------------------- figures
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.15)


def plot_learning_curves(run_dir, tag, title=None):
    """One row per phase: (left) train vs validation joint loss, (right) validation selection metrics."""
    import matplotlib.pyplot as plt
    hist = history(run_dir, tag)
    fig, axes = plt.subplots(len(hist), 2, figsize=(12, 3.1 * len(hist)), squeeze=False)
    for i, (p, (h, info)) in enumerate(hist.items()):
        best = info["best_epoch"]
        t = h.dropna(subset=["train_binary_bce"])
        a = axes[i, 0]
        a.plot(t.epoch, t.train_binary_bce + t.train_category_bce_conditional, color=PALETTE[tag], label="train loss")
        a.plot(t.epoch, t.val_binary_bce + t.val_category_bce_conditional, color="#4a5568", ls="--", label="validation loss")
        a.set_ylabel("binary BCE + cond. category BCE")
        a = axes[i, 1]
        a.plot(h.epoch, h.val_binary_macro_f1, color=PALETTE[tag], marker=".", label="val binary macro-F1 (selection)")
        a.plot(h.epoch, h.val_category_macro_f1_conditional, color="#4a5568", ls=":", label="val category macro-F1")
        a.set_ylim(0, 1)
        for a in axes[i]:
            a.axvline(best, color="#687588", ls="--", lw=1)
            a.set_xlabel("epoch (0 = incoming weights)"); a.legend(fontsize=8); _style(a)
        axes[i, 0].set_title(f"{PHASE_LABEL[p]}\nselected epoch {best} · {info['stop_reason'].replace('_', ' ')} after {info['epochs_completed']} epochs", fontsize=9, loc="left")
        axes[i, 1].set_title(f"\nvalidation = {info['validation_split']['name'].replace('_', ' ')} ({info['validation_split']['n']} images)", fontsize=9, loc="left")
    fig.suptitle(title or f"{NAMES[tag]} — learning curves", y=1.0, fontsize=12)
    fig.tight_layout()
    return fig


def plot_training_journey(run_dir):
    """C's three phases on one cumulative epoch axis, with B's real phases for reference."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 3.8))
    off = 0
    for p, (h, info) in history(run_dir, "C").items():
        x = h.epoch + off
        ax.axvspan(x.min(), x.max(), color="#f3e8ee" if PHASE_DOMAIN[p] == "synthetic" else "#e6f6f9", alpha=.7, lw=0)
        ax.plot(x, h.val_binary_macro_f1, color=PALETTE["C"], lw=2)
        ax.scatter([info["best_epoch"] + off], [info["best_score"]], color=PALETTE["C"], zorder=3, s=40)
        ax.text(x.min() + 1, 0.04, PHASE_LABEL[p].replace(" (", "\n("), fontsize=7.5, color="#4a5568")
        off = int(x.max())
    ax.plot([], [], color=PALETTE["C"], lw=2, label="C: validation binary macro-F1 (synthetic val, then real val)")
    off_b = off - len(history(run_dir, "C")["real_adaptation"][0]) + 1
    for p, (h, info) in history(run_dir, "B").items():
        x = h.epoch + off_b
        ax.plot(x, h.val_binary_macro_f1, color=PALETTE["B"], lw=1.5, alpha=.9)
        off_b = int(x.max())
    ax.plot([], [], color=PALETTE["B"], lw=1.5, label="B: real-only (real val), aligned to C's real stage")
    ax.set_ylim(0, 1); ax.set_xlabel("cumulative epoch"); ax.set_ylabel("validation binary macro-F1")
    ax.legend(fontsize=8, loc="lower right"); _style(ax)
    ax.set_title("Training journey — the synthetic→real drop at the domain switch, then recovery on real data", fontsize=11)
    fig.tight_layout()
    return fig


def plot_headline_bars(reports: dict, title="Identical 500-image shared real test"):
    import matplotlib.pyplot as plt
    keys = [("Binary macro-F1", lambda r: r["binary"]["macro_f1"]),
            ("Conditional category macro-F1", lambda r: r["categories_conditional"]["macro_f1"]),
            ("Conditional Hit@1", lambda r: next(x["rate"] for x in r["ranking_conditional"] if x["metric"] == "hit1"))]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (name, f) in zip(axes, keys):
        tags = list(reports)
        bars = ax.bar(tags, [f(reports[t]) for t in tags], color=[PALETTE[t] for t in tags])
        ax.set_ylim(0, 1); ax.set_title(name); ax.bar_label(bars, fmt="%.3f", padding=3); _style(ax)
    fig.suptitle(f"EfficientNet-B0 — {title}", fontsize=11)
    fig.tight_layout()
    return fig


def plot_confusions(reports: dict):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(reports), figsize=(3.8 * len(reports), 3.4))
    for ax, (tag, r) in zip(np.atleast_1d(axes), reports.items()):
        m = np.array(r["binary"]["confusion_matrix"])
        ax.imshow(m, cmap="Blues")
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, f"{v}\n({v / m[i].sum():.0%} of row)", ha="center", va="center", fontsize=9,
                    color="white" if v > m.max() / 2 else "black")
        ax.set_xticks([0, 1], ["clean", "misleading"]); ax.set_yticks([0, 1], ["clean", "misleading"])
        ax.set_xlabel("predicted (threshold 0.5)"); ax.set_ylabel("actual"); ax.set_title(NAMES[tag], fontsize=10)
    fig.tight_layout()
    return fig


def plot_category_bars(table: pd.DataFrame, categories, tags=TAGS, xlabel="Conditional per-category F1",
                       title="All 12 categories — identical 500-image test", palette=None, labels=None):
    """Slide-11 style: horizontal grouped bars, one group per category, support in the tick label."""
    import matplotlib.pyplot as plt
    palette = palette or PALETTE
    fig, ax = plt.subplots(figsize=(11, 6.4))
    x = np.arange(len(categories)); w = 0.8 / len(tags)
    for i, tag in enumerate(tags):
        vals = table.loc[categories, tag].fillna(0).values
        ax.barh(x + (i - (len(tags) - 1) / 2) * w, vals, height=w, color=palette[tag], label=(labels or NAMES).get(tag, tag))
    sup = table.loc[categories, "test support"].astype(int).values
    ax.set_yticks(x, [f"{c}  (n={s})" for c, s in zip(categories, sup)]); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xlabel(xlabel); ax.set_title(title); ax.legend(loc="lower right"); _style(ax)
    fig.tight_layout()
    return fig


def plot_roc_pr(preds: dict):
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve, roc_auc_score, average_precision_score
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for tag, p in preds.items():
        y = p["targets"][:, 0] > 0.5; s = p["probabilities"][:, 0]
        fpr, tpr, _ = roc_curve(y, s); pr, rc, _ = precision_recall_curve(y, s)
        axes[0].plot(fpr, tpr, color=PALETTE[tag], lw=2, label=f"{tag}  AUC {roc_auc_score(y, s):.3f}")
        axes[1].plot(rc, pr, color=PALETTE[tag], lw=2, label=f"{tag}  AP {average_precision_score(y, s):.3f}")
        th = s >= M.THRESHOLD
        axes[0].scatter([(th & ~y).sum() / (~y).sum()], [(th & y).sum() / y.sum()], color=PALETTE[tag], edgecolor="k", zorder=3)
        axes[1].scatter([(th & y).sum() / y.sum()], [(th & y).sum() / max(th.sum(), 1)], color=PALETTE[tag], edgecolor="k", zorder=3)
    axes[0].plot([0, 1], [0, 1], color="#cbd5e0", ls="--")
    base = next(iter(preds.values()))["targets"][:, 0].mean()
    axes[1].axhline(base, color="#cbd5e0", ls="--", label=f"prevalence {base:.2f}")
    axes[0].set(xlabel="false positive rate (clean charts flagged)", ylabel="true positive rate", title="Binary ROC — real test")
    axes[1].set(xlabel="recall (misleading)", ylabel="precision (misleading)", title="Binary precision–recall — real test")
    for a in axes:
        a.legend(fontsize=8); _style(a)
    fig.text(0.5, -0.01, "dots = the fixed operating threshold 0.5", ha="center", fontsize=8, color="#4a5568")
    fig.tight_layout()
    return fig


def plot_threshold_sweep(val_preds: dict, test_preds: dict):
    """Descriptive only: how binary macro-F1 would change with the threshold. 0.5 stays the protocol threshold."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import f1_score
    ts = np.linspace(0.05, 0.95, 37)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, preds, name in ((axes[0], val_preds, "validation used for selection"), (axes[1], test_preds, "real test")):
        for tag, p in preds.items():
            y = p["targets"][:, 0] > 0.5; s = p["probabilities"][:, 0]
            ax.plot(ts, [f1_score(y, s >= t, average="macro") for t in ts], color=PALETTE[tag], lw=2, label=tag)
        ax.axvline(0.5, color="#687588", ls="--", lw=1); ax.set_title(name, fontsize=10)
        ax.set_xlabel("binary threshold"); _style(ax); ax.legend(fontsize=8)
    axes[0].set_ylabel("binary macro-F1"); axes[0].set_ylim(0, 1)
    fig.suptitle("Threshold sensitivity (descriptive; the protocol threshold stays 0.5)", fontsize=10)
    fig.tight_layout()
    return fig


def plot_calibration(preds: dict, bins=10):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    edges = np.linspace(0, 1, bins + 1)
    for tag, p in preds.items():
        y = p["targets"][:, 0]; s = p["probabilities"][:, 0]
        idx = np.clip(np.digitize(s, edges) - 1, 0, bins - 1)
        xs, ys = [], []
        for b in range(bins):
            m = idx == b
            if m.sum() >= 5:
                xs.append(s[m].mean()); ys.append(y[m].mean())
        ax.plot(xs, ys, marker="o", color=PALETTE[tag], label=f"{tag} (Brier {np.mean((s - y) ** 2):.3f})")
    ax.plot([0, 1], [0, 1], color="#cbd5e0", ls="--")
    ax.set(xlabel="predicted probability (misleading)", ylabel="observed fraction misleading", title="Calibration — real test")
    ax.legend(fontsize=8); _style(ax)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------ paired statistics
def _bin_f1(y, s):
    from sklearn.metrics import f1_score
    return f1_score(y, s >= M.THRESHOLD, average="macro", labels=[0, 1], zero_division=0)


def _cat_f1(t, s):
    from sklearn.metrics import f1_score
    pos = t[:, 0] > 0.5
    return f1_score(t[pos, 1:] > 0.5, s[pos, 1:] >= M.THRESHOLD, average="macro", zero_division=0)


def paired_bootstrap(preds: dict, pairs, n_boot=2000, seed=42) -> pd.DataFrame:
    """Resample the SAME test images for both models (paired); 95% percentile CI of the difference."""
    rng = np.random.default_rng(seed)
    first = next(iter(preds.values()))
    t = first["targets"]; n = len(t)
    for p in preds.values():
        assert np.array_equal(p["targets"], t) and list(p["image_ids"]) == list(first["image_ids"])
    idx = rng.integers(0, n, size=(n_boot, n))
    rows = []
    for metric, f in (("binary macro-F1", lambda tt, s: _bin_f1(tt[:, 0] > 0.5, s[:, 0])), ("category macro-F1 (conditional)", _cat_f1)):
        for a, b in pairs:
            sa, sb = preds[a]["probabilities"], preds[b]["probabilities"]
            d = np.array([f(t[i], sa[i]) - f(t[i], sb[i]) for i in idx])
            obs = f(t, sa) - f(t, sb)
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append({"metric": metric, "comparison": f"{a} − {b}", "observed difference": obs, "95% CI low": lo,
                         "95% CI high": hi, f"P(difference ≤ 0) over {n_boot} resamples": float((d <= 0).mean()),
                         "CI excludes 0": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


def mcnemar(preds: dict, pairs) -> pd.DataFrame:
    """Exact McNemar test on per-image binary correctness (threshold 0.5)."""
    from scipy.stats import binomtest
    rows = []
    for a, b in pairs:
        y = preds[a]["targets"][:, 0] > 0.5
        ca = (preds[a]["probabilities"][:, 0] >= M.THRESHOLD) == y
        cb = (preds[b]["probabilities"][:, 0] >= M.THRESHOLD) == y
        n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
        p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        rows.append({"comparison": f"{a} vs {b}", "only first correct": n01, "only second correct": n10,
                     "both correct": int((ca & cb).sum()), "both wrong": int((~ca & ~cb).sum()), "exact McNemar p": p})
    return pd.DataFrame(rows)


def plot_bootstrap(boot: pd.DataFrame):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 2.9), sharey=True)
    for ax, (metric, g) in zip(axes, boot.groupby("metric", sort=False)):
        y = np.arange(len(g))
        ax.errorbar(g["observed difference"], y, xerr=[g["observed difference"] - g["95% CI low"], g["95% CI high"] - g["observed difference"]],
                    fmt="o", color="#2d3748", capsize=4)
        ax.axvline(0, color="#e53e3e", ls="--", lw=1)
        ax.set_yticks(y, g["comparison"]); ax.set_title(metric, fontsize=10); ax.set_xlabel("difference on the same 500 images (95% paired bootstrap CI)")
        _style(ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------- failure analysis
def plot_failure_taxonomy(analyses: dict):
    import matplotlib.pyplot as plt
    keys = ["binary_miss (failed to detect misleadingness)", "detected, wrong top-1 category (ranking error)",
            "detected, correct top-1 but no true category >= 0.5 (below threshold)", "detected, multilabel partially recovered at 0.5",
            "detected, exact category set"]
    short = ["missed (binary)", "wrong top-1 category", "right top-1, below 0.5", "multi-label partial", "exact category set"]
    colors = ["#e53e3e", "#ed8936", "#ecc94b", "#9ae6b4", "#38a169"]
    fig, ax = plt.subplots(figsize=(11, 2.6))
    for i, (tag, a) in enumerate(analyses.items()):
        t = a["failure_taxonomy"]; total = t["eligible_misleading_images"]; left = 0
        for k, s, c in zip(keys, short, colors):
            v = t[k] / total
            ax.barh(i, v, left=left, color=c, label=s if i == 0 else None)
            if v > .05:
                ax.text(left + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=8)
            left += v
    ax.set_yticks(range(len(analyses)), [NAMES[t] for t in analyses]); ax.invert_yaxis(); ax.set_xlim(0, 1)
    ax.set_xlabel("share of the real-test misleading charts (n = 345; other outcomes not shown)")
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.35)); _style(ax)
    fig.tight_layout()
    return fig


def class_activation_maps(model, images):
    """Exact CAM for the binary head: GAP -> Dense is linear (dropout is off at inference), so the
    binary logit equals the spatial mean of  feature_map @ w_binary + b.  Returns [N,7,7] maps (logit units)."""
    import keras
    from .model import WRAPPER_NAME
    fmap_model = keras.Model(model.input, model.get_layer(WRAPPER_NAME).output)
    fm = fmap_model(np.asarray(images, np.float32), training=False).numpy()
    w, b = model.get_layer("binary_logit").get_weights()
    return fm @ w[:, 0] + b[0]


def plot_cam_grid(images, cams, titles, ncols=4):
    import matplotlib.pyplot as plt
    from PIL import Image
    n = len(images); nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.4 * nrows), squeeze=False)
    lim = np.abs(cams).max()
    for ax, img, cam, t in zip(axes.flat, images, cams, titles):
        up = np.array(Image.fromarray(cam.astype(np.float32)).resize((224, 224), Image.BICUBIC))
        ax.imshow(img); ax.imshow(up, cmap="RdBu_r", alpha=.45, vmin=-lim, vmax=lim)
        ax.set_title(t, fontsize=8); ax.axis("off")
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def plot_examples(images, titles, ncols=4):
    import matplotlib.pyplot as plt
    n = len(images); nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.4 * nrows), squeeze=False)
    for ax, img, t in zip(axes.flat, images, titles):
        ax.imshow(img); ax.set_title(t, fontsize=8); ax.axis("off")
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def save(fig, figures_dir, name):
    """Save a slide-ready PNG (200 dpi) next to the run; never overwrites a file with different bytes silently."""
    figures_dir = Path(figures_dir); figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / f"{name}.png", dpi=200, bbox_inches="tight")
    return figures_dir / f"{name}.png"
