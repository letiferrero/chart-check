import json, collections
import numpy as np
from common import OUT
from analyze_lib import KEYS, info, load_live, metrics
live, err, rej = load_live(OUT / "live_test.jsonl")
print("errors", len(err), collections.Counter(e["error"][:90] for e in err), "rejected non-chart", rej)
for k in KEYS.values():
    p = {i: v for i, v in live[k].items() if v is not None}
    y = np.array([info[i]["y"] for i in p]); q = np.array(list(p.values())); ok = (q >= .5) == y
    print(f"\n== {k}: ", metrics(list(p), p))
    for name, m in [(">=0.999", q >= .999), (">=0.99", q >= .99), ("0.01-0.99", (q > .01) & (q < .99)), ("<=0.01", q <= .01)]:
        print(f"  {name:10s} {m.sum():3d} ({m.mean():.0%}) correct {ok[m].mean():.3f}" if m.any() else f"  {name}: 0")
    wrong = [i for i in p if (p[i] >= .99 and info[i]["y"] == 0) or (p[i] <= .01 and info[i]["y"] == 1)]
    print("  confidently WRONG:", len(wrong), wrong[:12])
    for name, f in [("tumblr+github (only misleading)", lambda s: s in ("tumblr", "github:leoyuholo")), ("reddit+imgur (mixed)", lambda s: s in ("i.redd.it", "i.imgur.com"))]:
        ids = [i for i in p if f(info[i]["source"])]
        print(f"  {name:32s}", metrics(ids, p))
print("\n== NEW images (live)")
new = {r["id"]: r for r in json.load(open(OUT / "new_list.json"))}
nl, err, rej = load_live(OUT / "live_new.jsonl")
dup = {i for i, v in json.load(open(OUT / "new_phash.json")).items() if v["ph"] <= 10}
print("errors", err, "rejected", rej, "already in dataset", sorted(dup))
print(f"{'image':22s} y  " + "  ".join(f"{k:>8s}" for k in KEYS.values()))
for i, r in new.items():
    print(f"{i:22s} {r['y']}  " + "  ".join(f"{nl[k][i]:8.4f}" if nl[k].get(i) is not None else "  reject" for k in KEYS.values()) + ("  (in dataset)" if i in dup else ""))
for k in KEYS.values():
    p = {i: v for i, v in nl[k].items() if v is not None and i not in dup}
    info2 = {i: {"y": new[i]["y"]} for i in p}
    print(k, metrics(list(p), p, info2), "extreme:", sum(v >= .99 or v <= .01 for v in p.values()))
