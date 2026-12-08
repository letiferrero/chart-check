import json
import numpy as np
from common import OUT
from dups import info
I = json.load(open(OUT / "image_info.json"))
A = np.array([[int(b) for b in x["ph"]] for x in I]); H = np.array([[int(b) for b in x["dh"]] for x in I])
res = {}
for r in json.load(open(OUT / "new_list.json")):
    x = info({"path": r["path"], "image_id": r["id"], "split": "new", "is_misleading": r["y"], "misleader": [], "chart_type": []})
    p = (A != np.array([int(b) for b in x["ph"]])).sum(1); d = (H != np.array([int(b) for b in x["dh"]])).sum(1)
    j = int(np.argmin(p + d))
    res[r["id"]] = {"nearest": I[j]["id"], "split": I[j]["split"], "ph": int(p[j]), "dh": int(d[j])}
    print(f"{r['id']:22s} {I[j]['id']:20s} {I[j]['split']:10s} ph={p[j]:3d} dh={d[j]:3d}", "<-- candidate" if p[j] <= 60 or d[j] <= 40 else "")
json.dump(res, open(OUT / "new_phash.json", "w"))
