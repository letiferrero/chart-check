"""The notebook's figures (matplotlib, static).

One colour per training regime, the same in every figure: A blue, B orange,
C aqua. Families are told apart by position (panels, groups), never by colour.
Every figure has a legend or direct labels, and every number is also in a table
in the notebook.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .metrics import THRESHOLD, multilabel_metrics
from .registry import FAMILIES, FAMILY_NAMES, REGIME_NAMES, REGIMES

REGIME_COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SYNTHETIC_SHADE = "#f2f2f2"


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 9.5,
        "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "axes.titlesize": 10.5,
        "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
        "lines.linewidth": 2, "figure.constrained_layout.use": True,
    })


def show(figure, name, folder=None):
    """Show a figure (in the notebook) and, with a folder, also save it as <name>.png."""
    if folder:
        from pathlib import Path
        Path(folder).mkdir(parents=True, exist_ok=True)
        figure.savefig(Path(folder) / f"{name}.png", bbox_inches="tight")
    plt.show()


def _legend_regimes(fig, regimes=REGIMES, **kw):
    handles = [plt.Line2D([], [], color=REGIME_COLORS[r], lw=6) for r in regimes]
    fig.legend(handles, [REGIME_NAMES[r] for r in regimes], loc="outside lower center",
               ncol=len(regimes), **kw)


# ---- learning curves ---------------------------------------------------------------------------

def learning_curves(histories, column, ylabel, title):
    """3x3 grid (family x regime) of one history column against epochs so far.

    Grey background = phases validated on synthetic charts; vertical lines =
    start of a new phase; ring = the selected checkpoint.
    """
    fig, axes = plt.subplots(3, 3, figsize=(12, 8.5), sharey=column != "train_loss")
    for row, family in enumerate(FAMILIES):
        for col, regime in enumerate(REGIMES):
            ax = axes[row, col]
            table = histories[f"{family}_{regime}"]
            color = REGIME_COLORS[regime]
            for phase, part in table.groupby("phase", sort=False):
                start, end = part.step.min(), part.step.max()
                if part.validation.iloc[0] == "synthetic":
                    ax.axvspan(start - 0.5, end + 0.5, color=SYNTHETIC_SHADE, zorder=0)
                if start > table.step.min():
                    ax.axvline(start - 0.5, color=MUTED, lw=0.8, ls=":")
                ax.text(start, 1.0, phase, transform=ax.get_xaxis_transform(), fontsize=7,
                        color=MUTED, va="bottom")
                ax.plot(part.step, part[column], color=color, marker="o", ms=2.5)
                chosen = part[part.selected]
                ax.plot(chosen.step, chosen[column], "o", ms=9, mfc="none", mec=TEXT, mew=1.5)
            ax.set_title(f"{FAMILY_NAMES[family]} {regime}", pad=12)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 2:
                ax.set_xlabel("epochs (all phases)")
    handles = [plt.Line2D([], [], color=REGIME_COLORS[r], lw=2) for r in REGIMES] + [
        plt.Line2D([], [], ls="", marker="o", ms=9, mfc="none", mec=TEXT),
        plt.Rectangle((0, 0), 1, 1, color=SYNTHETIC_SHADE)]
    labels = [REGIME_NAMES[r] for r in REGIMES] + ["selected checkpoint", "validated on synthetic"]
    fig.legend(handles, labels, loc="outside lower center", ncol=5)
    fig.suptitle(title, fontweight="bold")
    return fig


# ---- headline comparisons ------------------------------------------------------------------------

def metric_bars(results, intervals, metrics, title):
    """One panel per metric; groups = families, bars = A/B/C, whiskers = 95% bootstrap interval.

    results: {key: headline dict}; intervals: {(key, metric): (low, high)} or {}.
    """
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.6))
    axes = np.atleast_1d(axes)
    width = 0.26
    for ax, metric in zip(axes, metrics):
        for k, regime in enumerate(REGIMES):
            x = np.arange(len(FAMILIES)) + (k - 1) * width
            values = [results[f"{f}_{regime}"][metric] for f in FAMILIES]
            ax.bar(x, values, width - 0.03, color=REGIME_COLORS[regime], edgecolor="white", linewidth=1)
            for xi, f, v in zip(x, FAMILIES, values):
                ci = intervals.get((f"{f}_{regime}", metric))
                if ci:
                    ax.plot([xi, xi], ci, color=TEXT, lw=1)
                ax.text(xi, (ci[1] if ci else v) + 0.015, f"{v:.2f}", ha="center", fontsize=7, color=TEXT)
        ax.set_xticks(range(len(FAMILIES)), [FAMILY_NAMES[f] for f in FAMILIES])
        ax.set_ylim(0, 1.05)
        ax.set_title(metric)
        ax.grid(axis="x", visible=False)
    _legend_regimes(fig)
    fig.suptitle(title, fontweight="bold")
    return fig


def category_f1(predictions, labels, title):
    """Per-category F1 on the truly misleading test charts: one panel per family, A/B/C bars."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2), sharey=True)
    y = np.arange(len(labels))
    height = 0.27
    for ax, family in zip(axes, FAMILIES):
        for k, regime in enumerate(REGIMES):
            p = predictions[f"{family}_{regime}"]
            mask = p["targets"][:, 0].astype(bool)
            result = multilabel_metrics(p["targets"][mask, 1:], p["probabilities"][mask, 1:])
            ax.barh(y + (k - 1) * height, result["per_category"]["f1"], height - 0.03,
                    color=REGIME_COLORS[regime], edgecolor="white", linewidth=1)
        ax.set_title(FAMILY_NAMES[family])
        ax.set_xlim(0, 1)
        ax.set_xlabel("F1 (threshold 0.5)")
        ax.grid(axis="y", visible=False)
    support = predictions["siglip_C"]["targets"][predictions["siglip_C"]["targets"][:, 0] == 1, 1:].sum(0)
    axes[0].set_yticks(y, [f"{c} ({int(n)})" for c, n in zip(labels, support)])
    axes[0].invert_yaxis()
    _legend_regimes(fig)
    fig.suptitle(title, fontweight="bold")
    return fig


def roc_pr(predictions):
    """ROC (top) and precision-recall (bottom) of the binary decision, one column per family."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    for col, family in enumerate(FAMILIES):
        for regime in REGIMES:
            p = predictions[f"{family}_{regime}"]
            y, s = p["targets"][:, 0].astype(bool), p["probabilities"][:, 0]
            order = np.argsort(-s, kind="mergesort")
            tp, fp = np.cumsum(y[order]), np.cumsum(~y[order])
            tpr, fpr = np.r_[0, tp / y.sum()], np.r_[0, fp / (~y).sum()]
            precision = tp / (tp + fp)
            color = REGIME_COLORS[regime]
            axes[0, col].plot(fpr, tpr, color=color, label=REGIME_NAMES[regime])
            axes[1, col].plot(tp / y.sum(), precision, color=color)
            # the operating point at 0.5
            pred = s >= THRESHOLD
            axes[0, col].plot((pred & ~y).sum() / (~y).sum(), (pred & y).sum() / y.sum(), "o",
                              color=color, ms=8, mec="white", mew=2)
            axes[1, col].plot((pred & y).sum() / y.sum(), (pred & y).sum() / max(pred.sum(), 1), "o",
                              color=color, ms=8, mec="white", mew=2)
        axes[0, col].plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=":")
        axes[1, col].axhline(y.mean(), color=MUTED, lw=0.8, ls=":")
        axes[0, col].set(title=FAMILY_NAMES[family], xlabel="false-positive rate", ylabel="true-positive rate")
        axes[1, col].set(xlabel="recall", ylabel="precision", ylim=(0.5, 1.02))
    _legend_regimes(fig)
    fig.suptitle("Misleading vs clean on the 500 real test charts (dot = threshold 0.5; dotted = chance)",
                 fontweight="bold")
    return fig


def confusion_matrices(predictions):
    fig, axes = plt.subplots(3, 3, figsize=(9, 8.5))
    for row, family in enumerate(FAMILIES):
        for col, regime in enumerate(REGIMES):
            p = predictions[f"{family}_{regime}"]
            y, pred = p["targets"][:, 0].astype(bool), p["probabilities"][:, 0] >= THRESHOLD
            m = np.array([[(~y & ~pred).sum(), (~y & pred).sum()], [(y & ~pred).sum(), (y & pred).sum()]])
            ax = axes[row, col]
            ax.imshow(m / m.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    share = m[i, j] / m[i].sum()
                    ax.text(j, i, f"{m[i, j]}\n{share:.0%}", ha="center", va="center",
                            color="white" if share > 0.6 else TEXT, fontsize=9)
            ax.set_xticks([0, 1], ["clean", "misleading"])
            ax.set_yticks([0, 1], ["clean", "misleading"])
            ax.grid(False)
            ax.set_title(f"{FAMILY_NAMES[family]} {regime}")
            if col == 0:
                ax.set_ylabel("true")
            if row == 2:
                ax.set_xlabel("predicted")
    fig.suptitle("Confusion matrices on the real test (row-normalised shading)", fontweight="bold")
    return fig


def reliability(curves, title):
    """curves: {panel title: {line label: (y, probability)}}. 10 equal-width bins."""
    fig, axes = plt.subplots(1, len(curves), figsize=(4 * len(curves), 3.8), sharey=True)
    colors = [MUTED, "#6a4ce2"]   # raw grey, scaled violet (not a regime colour)
    for ax, (name, lines) in zip(np.atleast_1d(axes), curves.items()):
        ax.plot([0, 1], [0, 1], color=GRID, lw=1.5)
        for color, (label, (y, p)) in zip(colors, lines.items()):
            bins = np.minimum((p * 10).astype(int), 9)
            xs = [p[bins == b].mean() for b in range(10) if (bins == b).any()]
            ys = [y[bins == b].mean() for b in range(10) if (bins == b).any()]
            ax.plot(xs, ys, marker="o", ms=5, color=color, label=label)
        ax.set(title=name, xlabel="predicted probability of misleading", xlim=(0, 1), ylim=(0, 1))
        ax.legend(loc="upper left")
    np.atleast_1d(axes)[0].set_ylabel("share truly misleading")
    fig.suptitle(title, fontweight="bold")
    return fig


def preprocessing_examples(panels, title):
    """panels: {caption: HxWx3 array (0..1 or 0..255)}."""
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.6))
    for ax, (caption, array) in zip(np.atleast_1d(axes), panels.items()):
        array = np.asarray(array, dtype=np.float32)
        ax.imshow(np.clip(array / (255.0 if array.max() > 1.5 else 1.0), 0, 1))
        ax.set_title(caption, fontsize=8.5, fontweight="normal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(GRID)
    fig.suptitle(title, fontweight="bold")
    return fig
