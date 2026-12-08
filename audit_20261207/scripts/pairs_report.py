import json
import numpy as np
from common import OUT
from analyze_lib import KEYS, load_live
live, err, rej = load_live(OUT / "live_pairs.jsonl")
items = json.load(open(OUT / "pairs_list.json"))
print("errors", len(err), "rejected non-chart", rej)
for k in KEYS.values():
    a, b = [], []
    for it in items:
        if it["y"]:
            t, z = live[k].get(it["id"]), live[k].get(it["id"].replace("trunc", "zero"))
            if t is not None and z is not None:
                a.append(t); b.append(z)
    a, b = np.array(a), np.array(b)
    print(f"{k:7s} pairs={len(a)} truncated: mean {a.mean():.3f} flagged {(a>=.5).sum()} | from zero: mean {b.mean():.3f} flagged {(b>=.5).sum()} | truncated scores higher in {(a>b).sum()} | correct pairs (trunc>=.5 and zero<.5): {((a>=.5)&(b<.5)).sum()} | zero >=.99: {(b>=.99).sum()}")
