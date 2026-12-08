"""Run the served models with the serving code, one framework per process.

Usage: local.py torch|keras list.json out_prefix
torch: SigLIP scores + a pretrained (not fine-tuned) SigLIP embedding.
keras: CNN and EfficientNet scores.
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
M = os.environ["MODELDIR"]
mode, listing, prefix = sys.argv[1:4]
items = json.load(open(listing))

if mode == "torch":
    import torch
    torch.set_num_threads(8)
    from transformers import SiglipVisionModel
    from chart_check.api.siglip import MODEL_ID, REVISION, SiglipChartModel

    sig = SiglipChartModel(M + "/siglip_sequential_10k_real_binary.pt")
    fresh = SiglipVisionModel.from_pretrained(MODEL_ID, revision=REVISION, attn_implementation="eager").float().eval()
else:
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from chart_check.api.predictor import load_model

    cnn = load_model(M + "/cnn_from_scratch_real_only.keras")
    eff = load_model(M + "/efficientnet_b0_sequential_10k_real.keras")

res, emb = [], []
for n, it in enumerate(items, 1):
    im = Image.open(it["path"])
    im.load()
    r = {"id": it["id"]}
    if mode == "torch":
        hidden = sig.prefix(im)
        with torch.inference_mode():
            h = hidden
            for block in fresh.encoder.layers[-2:]:
                h = block(h, attention_mask=None)
                h = h[0] if isinstance(h, tuple) else h
            e = fresh.head(fresh.post_layernorm(h))[0].numpy()
        emb.append(e / np.linalg.norm(e))
        r["siglip"], r["siglip_cat"] = sig.predict_from_prefix(hidden)
    else:
        r["cnn"], r["cnn_cat"] = cnn.predict(im)
        r["eff"], r["eff_cat"] = eff.predict(im)
    res.append(r)
    if n % 100 == 0 or n == len(items):
        print(n, flush=True)
        json.dump(res, open(f"{prefix}_{mode}.json", "w"))
        if emb:
            np.save(f"{prefix}_emb.npy", np.array(emb, np.float32))
print("done", flush=True)
