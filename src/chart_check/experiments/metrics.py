"""The team's metrics, computed the same way for every model.

Inputs are the 13 columns every model gives: column 0 = "is the chart
misleading", columns 1-12 = the categories in the shared order. Thresholds are
fixed at 0.5 and never tuned.

- binary: misleading vs clean, on all images;
- conditional categories: the 12 categories on the truly misleading images only
  (what the category head was trained on);
- pipeline: categories counted only when the binary decision is positive, on
  all images (what a user of the website sees);
- ranking: Hit@1 (the top category is a true one) on truly misleading images,
  and Hit@2 / Both@2 on the images with exactly two true categories.
"""
from __future__ import annotations

import numpy as np

THRESHOLD = 0.5


def _f1(tp, fp, fn):
    denominator = 2 * tp + fp + fn
    return 0.0 if denominator == 0 else 2 * tp / denominator


def _safe(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def roc_auc(y, score):
    """Area under the ROC curve (Mann-Whitney, ties counted as 1/2)."""
    y = np.asarray(y).astype(bool)
    score = np.asarray(score, dtype=np.float64)
    positives, negatives = score[y], score[~y]
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    sorted_scores = score[order]
    # average ranks for ties
    i = 0
    while i < len(score):
        j = i
        while j + 1 < len(score) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rank_sum = ranks[y].sum()
    return float((rank_sum - len(positives) * (len(positives) + 1) / 2) / (len(positives) * len(negatives)))


def average_precision(y, score):
    """Average precision as in scikit-learn (step-wise, no interpolation)."""
    y = np.asarray(y).astype(bool)
    score = np.asarray(score, dtype=np.float64)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    y_sorted, s_sorted = y[order], score[order]
    distinct = np.where(np.diff(s_sorted))[0]
    thresholds = np.r_[distinct, len(y) - 1]
    tps = np.cumsum(y_sorted)[thresholds]
    fps = 1 + thresholds - tps
    precision = tps / (tps + fps)
    recall = tps / y.sum()
    recall_steps = np.diff(np.r_[0, recall])
    return float(np.sum(recall_steps * precision))


def binary_metrics(y, p, threshold=THRESHOLD):
    y = np.asarray(y).astype(bool)
    p = np.asarray(p, dtype=np.float64)
    pred = p >= threshold
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    f1_pos, f1_neg = _f1(tp, fp, fn), _f1(tn, fn, fp)
    recall, specificity = _safe(tp, tp + fn), _safe(tn, tn + fp)
    return {
        "accuracy": _safe(tp + tn, len(y)),
        "balanced_accuracy": (recall + specificity) / 2,
        "macro_f1": (f1_pos + f1_neg) / 2,
        "precision": _safe(tp, tp + fp),
        "recall": recall,
        "specificity": specificity,
        "roc_auc": roc_auc(y, p),
        "average_precision": average_precision(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def multilabel_metrics(Y, P, threshold=THRESHOLD):
    """Macro / micro F1 and per-category precision, recall, F1 and support."""
    Y = np.asarray(Y).astype(bool)
    pred = np.asarray(P) >= threshold
    tp = (pred & Y).sum(0)
    fp = (pred & ~Y).sum(0)
    fn = (~pred & Y).sum(0)
    per_f1 = np.array([_f1(a, b, c) for a, b, c in zip(tp, fp, fn)])
    per_precision = np.array([_safe(a, a + b) for a, b in zip(tp, fp)])
    per_recall = np.array([_safe(a, a + c) for a, c in zip(tp, fn)])
    return {
        "macro_f1": float(per_f1.mean()),
        "micro_f1": _f1(tp.sum(), fp.sum(), fn.sum()),
        "macro_precision": float(per_precision.mean()),
        "macro_recall": float(per_recall.mean()),
        "per_category": {"precision": per_precision, "recall": per_recall, "f1": per_f1,
                         "support": Y.sum(0)},
    }


def ranking_metrics(Y, P):
    """Hit@1 on truly misleading images; Hit@2 and Both@2 on images with exactly two categories."""
    Y = np.asarray(Y).astype(bool)
    P = np.asarray(P, dtype=np.float64)
    misleading = Y.any(1)
    order = np.argsort(-P, axis=1, kind="stable")
    top1 = Y[np.arange(len(Y)), order[:, 0]]
    two = Y.sum(1) == 2
    top2 = np.stack([Y[np.arange(len(Y)), order[:, 0]], Y[np.arange(len(Y)), order[:, 1]]], 1)
    return {
        "hit_at_1": float(top1[misleading].mean()),
        "hit_at_2_any_two_labels": float(top2[two].any(1).mean()) if two.any() else float("nan"),
        "both_at_2_two_labels": float(top2[two].all(1).mean()) if two.any() else float("nan"),
        "images_two_labels": int(two.sum()),
    }


def evaluate(targets, probabilities, threshold=THRESHOLD):
    """All metrics for one model on one split. targets/probabilities: (n, 13)."""
    targets = np.asarray(targets).astype(int)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    y, Y = targets[:, 0].astype(bool), targets[:, 1:].astype(bool)
    p, P = probabilities[:, 0], probabilities[:, 1:]
    misleading = y
    conditional = multilabel_metrics(Y[misleading], P[misleading], threshold)
    gated = np.where((p >= threshold)[:, None], P, 0.0)
    pipeline = multilabel_metrics(Y, gated, threshold)
    ranking = ranking_metrics(Y[misleading], P[misleading])
    return {"binary": binary_metrics(y, p, threshold), "conditional": conditional,
            "pipeline": pipeline, "ranking": ranking, "n": len(y), "n_misleading": int(y.sum())}


def headline(result) -> dict:
    """The numbers the team reports, flattened for one table row."""
    b, c, pl, r = result["binary"], result["conditional"], result["pipeline"], result["ranking"]
    return {
        "binary macro-F1": b["macro_f1"], "ROC-AUC": b["roc_auc"], "PR-AUC": b["average_precision"],
        "accuracy": b["accuracy"], "balanced acc.": b["balanced_accuracy"],
        "precision": b["precision"], "recall": b["recall"], "specificity": b["specificity"],
        "category macro-F1": c["macro_f1"], "category micro-F1": c["micro_f1"],
        "pipeline macro-F1": pl["macro_f1"], "Hit@1": r["hit_at_1"],
        "Hit@2 (2 labels)": r["hit_at_2_any_two_labels"], "Both@2 (2 labels)": r["both_at_2_two_labels"],
    }
