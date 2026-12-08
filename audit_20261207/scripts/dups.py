"""Exact and perceptual duplicates over the 2,603 real images, plus file properties."""
import hashlib, json
import numpy as np
from PIL import Image
from multiprocessing import Pool
from common import rows, OUT
Image.MAX_IMAGE_PIXELS = None

def dct_matrix(n):
    k = np.arange(n)[:, None]; i = np.arange(n)[None, :]
    return np.cos(np.pi * (2 * i + 1) * k / (2 * n))
D = dct_matrix(64)

def info(r):
    raw = open(r["path"], "rb").read()
    im = Image.open(r["path"]); fmt = im.format; mode = im.mode; w, h = im.size
    rgba = im.convert("RGBA")
    rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    g = np.asarray(rgb.convert("L").resize((64, 64), Image.LANCZOS), float)
    c = (D @ g @ D.T)[:16, :16].ravel()[1:]
    ph = (c > np.median(c)).astype(np.uint8)
    d = np.asarray(rgb.convert("L").resize((17, 16), Image.LANCZOS), float)
    dh = (d[:, 1:] > d[:, :-1]).astype(np.uint8).ravel()
    return {"id": r["image_id"], "split": r["split"], "y": r["is_misleading"], "labels": r["misleader"], "path": r["path"],
            "sha": hashlib.sha256(raw).hexdigest(), "pix": hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest(),
            "ph": "".join(map(str, ph)), "dh": "".join(map(str, dh)), "fmt": fmt, "mode": mode, "w": w, "h": h,
            "bytes": len(raw), "ct": r["chart_type"]}

if __name__ == "__main__":
    R = rows()
    with Pool(12) as p: I = p.map(info, R, chunksize=8)
    json.dump(I, open(OUT / "image_info.json", "w"))
    import collections
    for key in ["sha", "pix"]:
        g = collections.defaultdict(list)
        for x in I: g[x[key]].append(x)
        d = [v for v in g.values() if len(v) > 1]
        print(key, "duplicate groups", len(d), "cross-split", sum(len({x["split"] for x in v}) > 1 for v in d), "label conflicts", sum(len({x["y"] for x in v}) > 1 for v in d))
    P = np.array([[int(b) for b in x["ph"]] for x in I], np.int16)
    H = np.array([[int(b) for b in x["dh"]] for x in I], np.int16)
    def ham(A): s = A.sum(1); return (s[:, None] + s[None, :] - 2 * (A.astype(np.int32) @ A.T.astype(np.int32)))
    dp, dd = ham(P), ham(H)
    iu = np.triu_indices(len(I), 1)
    for t in [0, 10, 20, 30, 40, 50, 60]:
        m = dp[iu] <= t
        pr = [(I[i], I[j]) for i, j in zip(iu[0][m], iu[1][m])]
        cross = [(a, b) for a, b in pr if a["split"] != b["split"]]
        tt = [(a, b) for a, b in cross if "test" in (a["split"], b["split"])]
        print(f"phash<= {t}/255: pairs {len(pr)} cross {len(cross)} involving test {len(tt)} conflicting y {sum(a['y']!=b['y'] for a,b in pr)}")
    m = (dp[iu] <= 60) | (dd[iu] <= 30)
    cand = sorted([{"a": I[i]["id"], "b": I[j]["id"], "ph": int(dp[i, j]), "dh": int(dd[i, j])} for i, j in zip(iu[0][m], iu[1][m])], key=lambda c: c["ph"] + c["dh"])
    json.dump(cand, open(OUT / "phash_candidates.json", "w"))
    print("candidates", len(cand))
