import json
import numpy as np
from common import OUT
from analyze_lib import info, metrics, load_live, auc
T = {r["id"]: r for r in json.load(open(OUT / "all_torch.json"))}
K = {r["id"]: r for r in json.load(open(OUT / "all_keras.json"))}
ids = [r["id"] for r in json.load(open(OUT / "all_list.json"))]
E = np.load(OUT / "all_emb.npy"); S = E @ E.T; np.fill_diagonal(S, -1)
sp = np.array([info[i]["split"] for i in ids])
tr = np.where(sp == "train")[0]; te = np.where(sp == "test")[0]
best = {t: tr[np.argmax(S[t, tr])] for t in te}
for thr in [0.99, 0.97, 0.95, 0.93, 0.90]:
    c = [t for t in te if S[t, best[t]] >= thr]
    same = np.mean([info[ids[t]]["y"] == info[ids[best[t]]]["y"] for t in c]) if c else 0
    print(f"test images with a train neighbour >= {thr}: {len(c):3d} ({len(c)/len(te):.1%}), same label {same:.0%}")
live = load_live(OUT / "live_test.jsonl")[0]
for thr in [0.95, 0.90]:
    for k, p in live.items():
        p = {i: v for i, v in p.items() if v is not None}
        dirty = {ids[t] for t in te if S[t, best[t]] >= thr}
        print(f"thr {thr} {k:7s} without near-dups:", metrics([i for i in p if i not in dirty], p), "| only them:", metrics([i for i in p if i in dirty], p))
for s in ["train", "validation", "test"]:
    p = {i: T[i]["siglip"] for i in ids if info[i]["split"] == s}
    q = np.array(list(p.values()))
    print("siglip", s.ljust(10), metrics(list(p), p), f"extreme {((q>=.99)|(q<=.01)).mean():.1%}")
for k in ["cnn", "eff"]:
    for s in ["train", "validation", "test"]:
        p = {i: K[i][k] for i in K if info[i]["split"] == s}
        q = np.array(list(p.values()))
        print(k, s.ljust(10), "(partial)", metrics(list(p), p), f"extreme {((q>=.99)|(q<=.01)).mean():.1%}")
for k, src in [("siglip", T), ("cnn", K), ("eff", K)]:
    d = [abs(v - src[i][k]) for i, v in live[k].items() if i in src and v is not None]
    print("live vs local", k, len(d), f"max diff {max(d):.1e}")
# temperature from validation (SigLIP)
def z(i): p = np.clip(T[i]["siglip"], 1e-7, 1 - 1e-7); return np.log(p / (1 - p))
def arr(s): L = [i for i in ids if info[i]["split"] == s]; return np.array([z(i) for i in L]), np.array([info[i]["y"] for i in L])
zv, yv = arr("validation"); zt, yt = arr("test")
nll = lambda zz, y: np.mean(np.logaddexp(0, zz) - y * zz)
t = min(np.linspace(.5, 15, 1000), key=lambda t: nll(zv / t, yv))
pc = 1 / (1 + np.exp(-zt / t))
print(f"siglip temperature {t:.2f}: test NLL {nll(zt,yt):.3f}->{nll(zt/t,yt):.3f}, share>=.99 {np.mean(1/(1+np.exp(-zt))>=.99):.1%}->{np.mean(pc>=.99):.1%}, max {pc.max():.4f}")
from sheet import sheet
c = sorted([t for t in te if S[t, best[t]] >= .95], key=lambda t: -S[t, best[t]])[:14]
sheet([(info[ids[j]]["path"], f"{ids[j]} [{info[ids[j]]['split']}] y={info[ids[j]]['y']} sim={S[t,best[t]]:.3f}") for t in c for j in (t, best[t])], "/tmp/claude-1000/s/546405278406/scratchpad/emb.jpg", cols=4, cw=380, ch=260)
