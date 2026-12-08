import json, collections, os, urllib.parse as up
from common import OUT
U = {os.path.basename(x["image_path"]): x for x in json.load(open(OUT / "misviz_upstream.json"))}
I = json.load(open(OUT / "image_info.json"))
def source(url):
    p = up.urlparse(url or ""); h = p.netloc.lower().removeprefix("www.")
    if h == "raw.githubusercontent.com": h = "github:" + p.path.split("/")[1]
    if h.endswith("media.tumblr.com"): h = "tumblr"
    if h.endswith("wp.com"): h = "wordpress"
    return h or "(none)"
miss = 0
for x in I:
    u = U.get(os.path.basename(x["path"]))
    if u is None: miss += 1
    x["source"] = source(u.get("image_url") if u else None); x["url"] = u.get("image_url") if u else None
print("not matched upstream", miss, "label diff", sum(set(U[os.path.basename(x["path"])]["misleader"]) != set(x["labels"]) for x in I if os.path.basename(x["path"]) in U))
json.dump(I, open(OUT / "image_info.json", "w"))
C = collections.defaultdict(collections.Counter)
for x in I: C[x["source"]][x["y"]] += 1; C[x["source"]][x["split"]] += 1
print("sources", len(C))
for s, c in sorted(C.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))[:20]:
    print(f"{s:45s} n={c[0]+c[1]:5d} clean={c[0]:4d} misl={c[1]:5d}  tr/va/te={c['train']}/{c['validation']}/{c['test']}")
# how well do trivial features alone predict the label?
tr = [x for x in I if x["split"] == "train"]; te = [x for x in I if x["split"] == "test"]
def auc(y, s):
    pos = [v for v, t in zip(s, y) if t]; neg = [v for v, t in zip(s, y) if not t]
    return sum((p > n) + .5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
prior = sum(x["y"] for x in tr) / len(tr)
def rate(key):
    c = collections.defaultdict(lambda: [0, 0])
    for x in tr: c[key(x)][0] += x["y"]; c[key(x)][1] += 1
    s = [(c[key(x)][0] + 2 * prior) / (c[key(x)][1] + 2) for x in te]
    return auc([x["y"] for x in te], s), sum((v >= .5) == x["y"] for v, x in zip(s, te)) / len(te)
q = lambda v, vals: sum(v > t for t in vals)
def qs(f):
    v = sorted(map(f, tr)); return [v[int(len(v) * k / 10)] for k in range(1, 10)]
features = {"source": lambda x: x["source"], "file format": lambda x: x["fmt"], "colour mode": lambda x: x["mode"]}
for name, f in {"width": lambda x: x["w"], "height": lambda x: x["h"], "aspect": lambda x: x["w"] / x["h"], "bytes/pixel": lambda x: x["bytes"] / x["w"] / x["h"], "pixels": lambda x: x["w"] * x["h"]}.items():
    t = qs(f); features[name] = lambda x, f=f, t=t: q(f(x), t)
features["chart type (annotation)"] = lambda x: tuple(x["ct"])
print("\nTest set (majority-class accuracy %.3f). Single feature learned on train:" % (sum(x["y"] for x in te) / len(te)))
for n, f in features.items():
    a, acc = rate(f); print(f"  {n:25s} AUC {a:.3f}  acc {acc:.3f}")
