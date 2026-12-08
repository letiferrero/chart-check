"""Architecture-independent evaluator: ordered targets [N,13] + continuous scores [N,13] -> metrics.

Definitions follow results/cnn_from_scratch_sequential/evaluation_addendum/definitions.md (master):
* Binary: precision = TP/(TP+FP), recall = TP/(TP+FN). Binary macro-F1 = mean of the F1 of class 0
  and class 1 (NOT positive-class F1). Macro recall == balanced accuracy. ROC-AUC / AP use the
  continuous binary score. AP is sklearn average_precision (step-wise), not trapezoidal PR-AUC.
  Thresholded metrics use the frozen threshold 0.5.
* Categories, two separate populations:
  - conditional: all GROUND-TRUTH misleading images, regardless of the binary prediction;
  - pipeline: all images; category assignments suppressed where the binary prediction is negative.
  Macro = equal weight per category (all 12), micro = pooled decisions, weighted = by support.
  Exact match = whole 12-label set equal. Hamming loss = fraction of wrong label decisions.
  Per-label accuracy is NOT exact match and is not reported as category evidence.
  AP needs >=1 positive; AUC needs both classes. Otherwise None ("unavailable"); macro AP/AUC
  average only available categories and report how many were evaluable.
* Ranking (raw category scores, before thresholding; stable sort; ties broken in shared label order):
  - hit1: top-1 category in the true set. Denominator: all ground-truth misleading images.
  - hit2_any_two_labels / both_at2_two_labels / recall_at2_two_labels: images with EXACTLY two
    true categories. recall@2 = recovered labels / (2 x eligible images).
  - pipeline counterparts: same denominators; binary-negative predictions count as failures; the
    all-zero gated scores are never ranked.
  Empty populations are None (unavailable), never 0.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, hamming_loss, matthews_corrcoef, precision_recall_fscore_support,
                             roc_auc_score)

THRESHOLD = 0.5


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def _f(x):
    return None if x is None else float(x)


def binary_metrics(y_bin, score, threshold=THRESHOLD) -> dict:
    y = np.asarray(y_bin).astype(bool)
    s = np.asarray(score, dtype=np.float64)
    pred = s >= threshold
    pr, re, f1, sup = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    both = 0 < y.sum() < len(y)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)), "positives": int(y.sum()), "negatives": int((~y).sum()), "threshold": threshold,
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if both else None,
        "precision": float(pr[1]), "recall": float(re[1]), "specificity": float(re[0]),
        "positive_f1": float(f1[1]), "negative_f1": float(f1[0]),
        "macro_precision": float(pr.mean()), "macro_recall": float(re.mean()), "macro_f1": float(f1.mean()),
        "roc_auc": float(roc_auc_score(y, s)) if both else None,
        "average_precision": float(average_precision_score(y, s)) if y.any() else None,
        "mcc": float(matthews_corrcoef(y, pred)),
        "brier": float(brier_score_loss(y, np.clip(s, 0, 1))),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "confusion_matrix_layout": "rows=true [clean, misleading], cols=pred [clean, misleading]",
        "support": {"clean": int(sup[0]), "misleading": int(sup[1])},
    }


def category_metrics(truth, pred, scores, categories) -> dict:
    """truth/pred bool [n,12], scores float [n,12]."""
    truth = np.asarray(truth, bool); pred = np.asarray(pred, bool); scores = np.asarray(scores, np.float64)
    n = len(truth)
    if n == 0:
        return {"images": 0, "unavailable": True}
    g = {"images": int(n)}
    for avg in ("macro", "micro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(truth, pred, average=avg, zero_division=0)
        g.update({f"{avg}_precision": float(p), f"{avg}_recall": float(r), f"{avg}_f1": float(f)})
    g["exact_match_accuracy"] = float(accuracy_score(truth, pred))
    g["hamming_loss"] = float(hamming_loss(truth, pred))
    p, r, f, sup = precision_recall_fscore_support(truth, pred, average=None, zero_division=0, labels=list(range(truth.shape[1])))
    per = []
    for j, c in enumerate(categories):
        s = int(truth[:, j].sum())
        ap = float(average_precision_score(truth[:, j], scores[:, j])) if s > 0 else None
        auc = float(roc_auc_score(truth[:, j], scores[:, j])) if 0 < s < n else None
        per.append({"category": c, "support": s, "predicted_positives": int(pred[:, j].sum()),
                    "true_positives": int((pred[:, j] & truth[:, j]).sum()),
                    "precision": float(p[j]), "recall": float(r[j]), "f1": float(f[j]), "AP": ap, "ROC_AUC": auc})
    for key in ("AP", "ROC_AUC"):
        vals = [x[key] for x in per if x[key] is not None]
        g[f"macro_{key}"] = float(np.mean(vals)) if vals else None
        g[f"{key}_evaluable_categories"] = len(vals)
        g[f"{key}_unavailable_categories"] = [x["category"] for x in per if x[key] is None]
    g["averaging_policy"] = "macro over all 12 categories (zero_division=0); macro AP/AUC over available categories only"
    g["per_category"] = per
    return g


def ranking_metrics(truth_cat, scores, gate=None) -> list:
    """truth_cat bool [N,12] (all images), scores [N,12] raw; gate bool [N] (binary predicted positive) or None."""
    truth = np.asarray(truth_cat, bool)
    n = len(truth)
    pos = truth.any(axis=1)
    two = pos & (truth.sum(axis=1) == 2)
    rank = np.argsort(-np.asarray(scores, np.float64), axis=1, kind="stable")   # ties -> lower index (label order) first
    ranked = np.take_along_axis(truth, rank, axis=1)
    recovered = ranked[:, :2].sum(axis=1)
    g = np.ones(n, bool) if gate is None else np.asarray(gate, bool)
    out = []
    for metric, values, eligible, mult in (("hit1", ranked[:, 0], pos, 1),
                                           ("hit2_any_two_labels", recovered > 0, two, 1),
                                           ("both_at2_two_labels", recovered == 2, two, 1),
                                           ("recall_at2_two_labels", recovered, two, 2)):
        num = int((np.asarray(values, int) * g)[eligible].sum())
        cnt = int(eligible.sum())
        den = cnt * mult
        out.append({"metric": metric, "numerator": num, "eligible_images": cnt, "denominator": den,
                    "rate": (num / den) if den else None})
    return out


def evaluate(targets, scores, categories, threshold=THRESHOLD) -> dict:
    """targets: {0,1} [N,13]; scores: PROBABILITIES [N,13] (apply sigmoid to logits first, exactly once)."""
    y = np.asarray(targets, np.float64)
    s = np.asarray(scores, np.float64)
    assert y.shape == s.shape and y.shape[1] == 1 + len(categories), (y.shape, s.shape)
    assert np.isin(y, [0, 1]).all() and np.isfinite(s).all() and ((s >= 0) & (s <= 1)).all(), "scores must be probabilities"
    truth = y[:, 1:] > 0.5
    pos = y[:, 0] > 0.5
    assert np.array_equal(pos, truth.any(axis=1))
    bpred = s[:, 0] >= threshold
    cpred = s[:, 1:] >= threshold
    pipe_pred = cpred & bpred[:, None]
    pipe_scores = s[:, 1:] * bpred[:, None]
    return {
        "threshold": threshold, "n": int(len(y)), "misleading": int(pos.sum()),
        "binary": binary_metrics(pos, s[:, 0], threshold),
        "categories_conditional": category_metrics(truth[pos], cpred[pos], s[pos, 1:], categories),
        "categories_pipeline": category_metrics(truth, pipe_pred, pipe_scores, categories),
        "ranking_conditional": ranking_metrics(truth, s[:, 1:], gate=None),
        "ranking_pipeline": ranking_metrics(truth, s[:, 1:], gate=bpred),
    }


def selection_scores(targets, logits, threshold=THRESHOLD) -> dict:
    """Cheap per-epoch selection metrics from LOGITS (sigmoid applied here, once)."""
    s = sigmoid(logits)
    y = np.asarray(targets) > 0.5
    pos = y[:, 0]
    _, _, f1, _ = precision_recall_fscore_support(pos, s[:, 0] >= threshold, labels=[0, 1], zero_division=0)
    _, _, cf1, _ = precision_recall_fscore_support(y[pos, 1:], s[pos, 1:] >= threshold, average="macro", zero_division=0)
    return {"binary_macro_f1": float(f1.mean()), "category_macro_f1_conditional": float(cf1)}
