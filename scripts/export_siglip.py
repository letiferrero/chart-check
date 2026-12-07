"""Export the verified sequential checkpoint; never run training.

Usage: PYTHONPATH=src python scripts/export_siglip.py CHECKPOINT OUTPUT.pt
"""
import argparse
import hashlib
from pathlib import Path

import torch

from chart_check.api.siglip import FORMAT, MODEL_ID, REVISION, validate_metadata
from chart_check.preprocessing import ISSUE_LABELS

SOURCE_SHA256 = "c36f896ce255a762dc563f835f213c48c4fb821d4a39942a6861d63512277b70"


def export(source, destination):
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError("Not the selected real-adaptation best_binary checkpoint")
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if checkpoint["stage"] != "real_adaptation" or checkpoint["category_order"] != list(ISSUE_LABELS):
        raise ValueError("Checkpoint stage or category order differs")
    payload = {
        "format": FORMAT, "model_id": MODEL_ID, "revision": REVISION,
        "category_order": list(ISSUE_LABELS), "stage": "real_adaptation",
        "selection": "binary_macro_f1", "threshold": 0.5,
        "prefix_storage_dtype": "float16", "source_sha256": digest,
        "epoch": checkpoint["epoch"], "config_sha256": checkpoint["config_sha256"],
        "model_state_dict": checkpoint["model_state_dict"],
    }
    validate_metadata(payload)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".pt.part")
    torch.save(payload, temporary)
    validate_metadata(torch.load(temporary, map_location="cpu", weights_only=True))
    temporary.replace(destination)
    checksum = hashlib.sha256(destination.read_bytes()).hexdigest()
    destination.with_suffix(".pt.sha256").write_text(f"{checksum}  {destination.name}\n")
    print(f"Exported: {destination}\nSHA256: {checksum}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
