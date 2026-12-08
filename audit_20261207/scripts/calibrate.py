"""Temperature scaling fitted on the 395 VALIDATION images only; test is only measured.
T > 0 keeps every decision at 0.5 (sign of the logit is unchanged)."""
import json
import numpy as np
from common import OUT
from analyze_lib import info, load_live
T = {r["id"]: r for r in json.load(open(OUT / "all_torch.json"))}
K = {r["id"]: r for r in json.load(open(OUT / "all_keras.json"))}
labels = json.load(open(OUT.parents[1] / "SigLIP-Shared-Real-Protocol/real-data-protocol/labels.json"))
def lg(p): p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12); return np.log(p / (1 - p))
def nll(z, y): return float(np.mean(np.logaddexp(0, z) - y * z))
def fit(z, y): return float(min(np.exp(np.linspace(np.log(.25), np.log(20), 2000)), key=lambda t: nll(z / t, y)))
def ece(z, y):
    p = 1 / (1 + np.exp(-z)); c = np.where(p >= .5, p, 1 - p); ok = (p >= .5) == y
    b = np.digitize(c, [.6, .7, .8, .9, .99]); return sum((b == k).mean() * abs(ok[b == k].mean() - c[b == k].mean()) for k in set(b))
out = {}
for k, src in [("siglip", T), ("cnn", K), ("eff", K)]:
    d = {}
    for part in ["validation", "test"]:
        ids = [i for i in src if info[i]["split"] == part]
        d[part] = (lg([src[i][k] for i in ids]), np.array([info[i]["y"] for i in ids]),
                   lg([src[i][k + "_cat"] for i in ids]),
                   np.array([[float(c in info[i]["labels"]) for c in labels] for i in ids]))
    zb, yb, zc, yc = d["validation"]
    tb = fit(zb, yb)
    pos = yb == 1  # category head is trained and used only on misleading charts
    tc = fit(zc[pos].ravel(), yc[pos].ravel())
    out[k] = {"binary": round(tb, 3), "categories": round(tc, 3)}
    zt, yt, zct, yct = d["test"]
    p0, p1 = 1 / (1 + np.exp(-zt)), 1 / (1 + np.exp(-zt / tb))
    print(f"{k:6s} T_binary={tb:.2f} T_cat={tc:.2f} | TEST binary NLL {nll(zt,yt):.3f}->{nll(zt/tb,yt):.3f} ECE {ece(zt,yt):.3f}->{ece(zt/tb,yt):.3f} "
          f">=.99 {np.mean(p0>=.99):.0%}->{np.mean(p1>=.99):.0%} decisions changed {int(((p0>=.5)!=(p1>=.5)).sum())}"
          + (f" (n test={len(yt)})" if len(yt) < 500 else ""))
    pt = yt == 1
    c0, c1 = 1 / (1 + np.exp(-zct[pt])), 1 / (1 + np.exp(-zct[pt] / tc))
    print(f"       categories on misleading test charts: NLL {nll(zct[pt].ravel(),yct[pt].ravel()):.3f}->{nll(zct[pt].ravel()/tc,yct[pt].ravel()):.3f} "
          f">=.99 {np.mean(c0>=.99):.1%}->{np.mean(c1>=.99):.1%} warnings changed {int(((c0>=.5)!=(c1>=.5)).sum())}")
json.dump(out, open(OUT / "temperatures.json", "w"), indent=1)
# agreement of the three models on the live test
live = load_live(OUT / "live_test.jsonl")[0]
ids = [i for i in live["siglip"] if all(live[m].get(i) is not None for m in live)]
y = np.array([info[i]["y"] for i in ids]); v = np.array([[live[m][i] >= .5 for m in ["siglip", "cnn", "eff"]] for i in ids])
agree = v.all(1) | (~v).all(1)
print(f"\nall 3 agree on {agree.mean():.0%} of test: SigLIP accuracy there {(v[agree,0]==y[agree]).mean():.3f}; where they disagree {(v[~agree,0]==y[~agree]).mean():.3f} (n={(~agree).sum()})")
s = np.array([live["siglip"][i] for i in ids]); mid = (s > .1) & (s < .9)
print(f"SigLIP between 0.1 and 0.9: {mid.mean():.0%} of test, accuracy {((s[mid]>=.5)==y[mid]).mean():.3f}; outside {((s[~mid]>=.5)==y[~mid]).mean():.3f}")
