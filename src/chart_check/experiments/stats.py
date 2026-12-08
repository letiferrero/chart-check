"""Paired comparisons on the same 500 test images.

- paired bootstrap: resample the 500 images (with replacement) 2,000 times and
  recompute the metric for both models on the same resample; the 95% interval
  of the difference says how much of it could be sampling noise;
- exact McNemar test: among the images where exactly one of the two models is
  right about "misleading or not", is one model right more often than chance?
"""
from __future__ import annotations

from math import comb

import numpy as np

from .metrics import THRESHOLD, multilabel_metrics


def _binary_macro_f1(t, p):
    y, pred = t[:, 0] >= 0.5, p[:, 0] >= THRESHOLD
    tp, fp = np.sum(pred & y), np.sum(pred & ~y)
    fn, tn = np.sum(~pred & y), np.sum(~pred & ~y)
    f1 = lambda a, b, c: 2 * a / (2 * a + b + c) if (2 * a + b + c) else 0.0
    return (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2


def _category_macro_f1(t, p):
    m = t[:, 0].astype(bool)
    return multilabel_metrics(t[m, 1:], p[m, 1:])["macro_f1"]


METRICS = {"binary macro-F1": _binary_macro_f1, "category macro-F1": _category_macro_f1}


def paired_bootstrap(targets, p_first, p_second, metric="binary macro-F1", n=2000, seed=42):
    """Observed difference (second - first) and its 95% bootstrap interval."""
    f = METRICS[metric]
    rng = np.random.default_rng(seed)
    t = np.asarray(targets)
    observed = f(t, p_second) - f(t, p_first)
    diffs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(t), len(t))
        diffs[i] = f(t[idx], p_second[idx]) - f(t[idx], p_first[idx])
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"difference": float(observed), "ci_low": float(low), "ci_high": float(high),
            "samples": diffs}


def mcnemar(targets, p_first, p_second, threshold=THRESHOLD):
    """Exact two-sided McNemar test on the binary decisions."""
    y = np.asarray(targets)[:, 0].astype(bool)
    right_first = (np.asarray(p_first)[:, 0] >= threshold) == y
    right_second = (np.asarray(p_second)[:, 0] >= threshold) == y
    b = int((right_first & ~right_second).sum())   # only the first model right
    c = int((~right_first & right_second).sum())   # only the second model right
    n = b + c
    k = min(b, c)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"only first right": b, "only second right": c, "p_value": p}
