"""The shared data protocol: which images are in which split, and their labels.

All three families were trained and evaluated on exactly these memberships
(Letizia Ferrero's protocol packages, copied unchanged into experiments/protocol/):

- real charts (Misviz, UKPLab): 1,708 train / 395 validation / 500 test;
  real/validation/34 is excluded;
- synthetic charts (Misviz-synth): the shared 10,000-image training selection
  and the original 1,858-image synthetic validation split.

The manifests hold IDs and labels only. The images are downloaded separately
(see the notebook's data section) and are needed only to train or to re-run
inference.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .registry import REPO

PROTOCOL = REPO / "experiments" / "protocol"
REAL_PACKAGE = PROTOCOL / "siglip_shared_real_protocol" / "real-data-protocol"
SYNTHETIC_PACKAGE = PROTOCOL / "siglip_shared_10k_protocol" / "sequential_protocol"
REAL_MANIFEST_SHA256 = "4c6dd7d8dce2a7cf060175e54620ea9112c36aaa377ecb24408ec766bb21226e"
SYNTHETIC_10K_SHA256 = "89d9310cf540f18fc3bb9f69b2076c08e7e50846816a54e58e4ca894cc7d3bcf"
EXCLUDED = "real/validation/34"

# Where the raw data goes (scripts/download_real.py, scripts/download_synthetic.py).
DATA = Path(os.environ.get("CHART_CHECK_DATA", REPO / "raw_data"))
REAL_DATA = DATA / "real" / "hf_dataset"
SYNTHETIC_DATA = DATA / "synthetic"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def labels() -> list[str]:
    return json.loads((REAL_PACKAGE / "labels.json").read_text())


def real_manifest() -> pd.DataFrame:
    return pd.read_json(REAL_PACKAGE / "real_manifest.jsonl", lines=True)


def synthetic_train() -> pd.DataFrame:
    return pd.read_json(SYNTHETIC_PACKAGE / "manifests" / "synthetic_train_10k.jsonl", lines=True)


def synthetic_validation() -> pd.DataFrame:
    return pd.read_json(PROTOCOL / "synthetic_validation.jsonl", lines=True)


def targets(frame: pd.DataFrame) -> np.ndarray:
    """(n, 13): is_misleading, then the 12 categories in the shared order."""
    names = labels()
    cats = np.array([[float(c in row) for c in names] for row in frame["misleader"]], dtype=np.float32)
    return np.c_[frame["is_misleading"].to_numpy(np.float32), cats]


def checks() -> pd.DataFrame:
    """Every protocol check, as a table (all must say True)."""
    real, names = real_manifest(), labels()
    syn, val = synthetic_train(), synthetic_validation()
    split = real.groupby("split").image_id.apply(set)
    rows = [
        ("real manifest SHA-256 is the agreed one", _sha(REAL_PACKAGE / "real_manifest.jsonl") == REAL_MANIFEST_SHA256),
        ("10k synthetic manifest SHA-256 is the agreed one",
         _sha(SYNTHETIC_PACKAGE / "manifests" / "synthetic_train_10k.jsonl") == SYNTHETIC_10K_SHA256),
        ("labels: 12 unique categories, same file in both packages",
         len(set(names)) == 12 and names == json.loads((SYNTHETIC_PACKAGE / "labels.json").read_text())),
        ("real split sizes 1,708 / 395 / 500",
         real.split.value_counts().to_dict() == {"train": 1708, "validation": 395, "test": 500}),
        ("real image IDs unique", real.image_id.is_unique),
        (f"{EXCLUDED} excluded", EXCLUDED not in set(real.image_id)),
        ("real train / validation / test do not overlap",
         not (split["train"] & split["validation"] or split["train"] & split["test"] or split["validation"] & split["test"])),
        ("real is_misleading == has at least one category",
         (real.is_misleading == real.misleader.map(bool).astype(int)).all()),
        ("real categories are all known", all(set(m) <= set(names) for m in real.misleader)),
        ("synthetic train: 10,000 unique images", len(syn) == 10000 and syn.image_id.is_unique),
        ("synthetic validation: 1,858 unique images", len(val) == 1858 and val.image_id.is_unique),
        ("synthetic train and validation do not overlap", not set(syn.image_id) & set(val.image_id)),
        ("synthetic categories are the same 12", set(c for m in syn.misleader for c in m) == set(names)),
    ]
    return pd.DataFrame(rows, columns=["check", "passed"])


def summary() -> pd.DataFrame:
    """Images, misleading share and images per category, for every split."""
    names = labels()
    parts = {"synthetic train (10k)": synthetic_train(), "synthetic validation": synthetic_validation()}
    real = real_manifest()
    for s in ["train", "validation", "test"]:
        parts[f"real {s}"] = real[real.split == s]
    rows = []
    for name, frame in parts.items():
        t = targets(frame)
        row = {"split": name, "images": len(frame), "misleading": int(t[:, 0].sum()),
               "misleading %": 100 * t[:, 0].mean()}
        row.update({c: int(v) for c, v in zip(names, t[:, 1:].sum(0))})
        rows.append(row)
    return pd.DataFrame(rows).set_index("split")


def real_dataset(root: Path | None = None):
    """The original real dataset (Hugging Face save_to_disk), or None if not downloaded."""
    root = Path(root or REAL_DATA)
    if not root.exists():
        return None
    from datasets import load_from_disk
    if (root / "dataset_dict.json").is_file():
        return load_from_disk(str(root))
    return {s: load_from_disk(str(root / s)) for s in ["train", "validation", "test"] if (root / s).exists()}


def real_images(split: str, root: Path | None = None):
    """(image_id, PIL image) for one real split, in manifest order; None without the data."""
    raw = real_dataset(root)
    if raw is None:
        return None
    frame = real_manifest().query("split == @split")

    def generate():
        for row in frame.itertuples():
            yield row.image_id, raw[row.original_split][int(row.original_index)]["image"]
    return generate()
