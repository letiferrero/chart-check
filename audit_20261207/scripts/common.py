import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "audit_20261207" / "results"
MODELS = ["siglip_sequential_10k_real_binary", "cnn_from_scratch_real_only", "efficientnet_b0_sequential_10k_real"]

def rows():
    meta = {s: [json.loads(l) for l in open(ROOT / "misviz" / s / "metadata.jsonl")] for s in ["train", "validation", "test"]}
    out = []
    for l in open(ROOT / "SigLIP-Shared-Real-Protocol/real-data-protocol/real_manifest.jsonl"):
        r = json.loads(l)
        m = meta[r["original_split"]][r["original_index"]]
        r["path"] = str(ROOT / "misviz" / r["original_split"] / m["file_name"])
        r["chart_type"] = m["chart_type"]
        out.append(r)
    return out
