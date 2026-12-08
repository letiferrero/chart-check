"""Shared helpers."""
import collections, json
import numpy as np
from common import OUT

KEYS = {"siglip_sequential_10k_real_binary": "siglip", "cnn_from_scratch_real_only": "cnn",
        "efficientnet_b0_sequential_10k_real": "eff"}
info = {x["id"]: x for x in json.load(open(OUT / "image_info.json"))}


def load_live(path):
    live, errors, rejected = collections.defaultdict(dict), [], collections.Counter()
    for line in open(path):
        r = json.loads(line)
        if "response" not in r:
            errors.append(r)
            continue
        if r["response"].get("is_chart") is False:
            rejected[KEYS[r["model"]]] += 1
        live[KEYS[r["model"]]][r["id"]] = r["response"].get("binary_score")
    return live, errors, dict(rejected)


def auc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p, kind="mergesort")
    values, inverse, counts = np.unique(p[order], return_inverse=True, return_counts=True)
    ranks = np.empty(len(p))
    ranks[order] = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    pos = y.sum()
    neg = len(y) - pos
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)) if pos and neg else float("nan")


def metrics(ids, p, meta=info):
    y = np.array([meta[i]["y"] for i in ids])
    p = np.array([p[i] for i in ids])
    h = p >= 0.5
    f1 = [2 * ((h == c) & (y == c)).sum() / max((h == c).sum() + (y == c).sum(), 1) for c in (0, 1)]
    rec = (h & (y == 1)).sum() / max((y == 1).sum(), 1)
    spec = (~h & (y == 0)).sum() / max((y == 0).sum(), 1)
    return (f"n={len(y):4d} pos={y.mean():.2f} acc={(h == y).mean():.3f} macroF1={np.mean(f1):.3f} "
            f"AUC={auc(y, p):.3f} recall={rec:.3f} specificity={spec:.3f}")
