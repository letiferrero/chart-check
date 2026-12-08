"""Metrics, confidence, calibration, source confounding and near-duplicate effect."""
import collections
import json

import numpy as np

from common import OUT

KEYS = {"siglip_sequential_10k_real_binary": "siglip", "cnn_from_scratch_real_only": "cnn",
        "efficientnet_b0_sequential_10k_real": "eff"}
info = {x["id"]: x for x in json.load(open(OUT / "image_info.json"))}
local = {r["id"]: r for r in json.load(open(OUT / "all_pred.json"))}
live, errors, rejected = collections.defaultdict(dict), [], collections.Counter()
for line in open(OUT / "live_test.jsonl"):
    r = json.loads(line)
    if "response" not in r:
        errors.append(r)
        continue
    if r["response"].get("is_chart") is False:
        rejected[KEYS[r["model"]]] += 1
    live[KEYS[r["model"]]][r["id"]] = r["response"].get("binary_score")


def auc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p, kind="mergesort")
    values, inverse, counts = np.unique(p[order], return_inverse=True, return_counts=True)
    ranks = np.empty(len(p))
    ranks[order] = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    pos = y.sum()
    neg = len(y) - pos
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)) if pos and neg else float("nan")


def metrics(ids, p):
    y = np.array([info[i]["y"] for i in ids])
    p = np.array([p[i] for i in ids])
    h = p >= 0.5
    f1 = [2 * ((h == c) & (y == c)).sum() / max((h == c).sum() + (y == c).sum(), 1) for c in (0, 1)]
    rec = (h & (y == 1)).sum() / max((y == 1).sum(), 1)
    spec = (~h & (y == 0)).sum() / max((y == 0).sum(), 1)
    return (f"n={len(y):4d} pos={y.mean():.2f} acc={(h == y).mean():.3f} macroF1={np.mean(f1):.3f} "
            f"AUC={auc(y, p):.3f} recall={rec:.3f} specificity={spec:.3f}")


def ece(y, p):
    conf = np.where(p >= 0.5, p, 1 - p)
    ok = (p >= 0.5) == y
    bins = np.digitize(conf, [0.6, 0.7, 0.8, 0.9, 0.99])
    return sum((bins == b).mean() * abs(ok[bins == b].mean() - conf[bins == b].mean()) for b in set(bins))


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def nll(y, z):
    return float(np.mean(np.logaddexp(0, z) - y * z))


split = {s: [i for i in info if info[i]["split"] == s] for s in ["train", "validation", "test"]}
mixed = {"i.redd.it", "i.imgur.com"}
print("live errors:", len(errors), [e["error"][:80] for e in errors[:5]], "| rejected as non-chart:", dict(rejected))
for model, k in KEYS.items():
    print(f"\n================ {k} ================")
    pl = {i: v for i, v in live[k].items() if v is not None}
    lp = {i: local[i][k] for i in local}
    common = [i for i in pl]
    diff = np.array([abs(pl[i] - lp[i]) for i in common])
    print(f"live vs local on {len(common)} test images: max diff {diff.max():.2e}, decision changes "
          f"{sum((pl[i] >= .5) != (lp[i] >= .5) for i in common)}")
    print("LIVE test      ", metrics(common, pl))
    for s in split:
        print(f"local {s:9s}", metrics(split[s], lp))
    y = np.array([info[i]["y"] for i in common])
    p = np.array([pl[i] for i in common])
    ok = (p >= .5) == y
    for name, m in [(">=0.999", p >= .999), (">=0.99", p >= .99), ("<=0.01", p <= .01), ("<=0.001", p <= .001)]:
        print(f"  test score {name:8s}: {m.sum():3d} ({m.mean():.1%})  correct {ok[m].mean() if m.any() else float('nan'):.3f}")
    for s in ["train", "test"]:
        q = np.array([lp[i] for i in split[s]])
        print(f"  share extreme (>=.99 or <=.01) on {s}: {((q >= .99) | (q <= .01)).mean():.1%}")
    # temperature fitted on VALIDATION only, then measured on test
    yv = np.array([info[i]["y"] for i in split["validation"]])
    zv = logit(np.array([lp[i] for i in split["validation"]]))
    T = min(np.exp(np.linspace(np.log(.3), np.log(20), 600)), key=lambda t: nll(yv, zv / t))
    yt = np.array([info[i]["y"] for i in split["test"]])
    zt = logit(np.array([lp[i] for i in split["test"]]))
    pt, pc = 1 / (1 + np.exp(-zt)), 1 / (1 + np.exp(-zt / T))
    print(f"  calibration: T(val)={T:.2f}  test ECE {ece(yt, pt):.3f} -> {ece(yt, pc):.3f}  "
          f"NLL {nll(yt, zt):.3f} -> {nll(yt, zt / T):.3f}  share >=.99 {np.mean(pt >= .99):.1%} -> {np.mean(pc >= .99):.1%}")
    print("  by source (test):")
    for name, f in [("tumblr", lambda s: s == "tumblr"), ("github gallery", lambda s: s == "github:leoyuholo"),
                    ("reddit+imgur", lambda s: s in mixed), ("reddit", lambda s: s == "i.redd.it"),
                    ("imgur", lambda s: s == "i.imgur.com")]:
        ids = [i for i in split["test"] if f(info[i]["source"])]
        print(f"    {name:15s}", metrics(ids, lp))
