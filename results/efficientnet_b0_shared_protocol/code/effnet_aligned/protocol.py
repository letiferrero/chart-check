"""Load and verify the shared Chart Check protocol packages. No split is ever created here.

Sources of truth (copied unchanged into efficientnet_aligned/protocol/):
* siglip_shared_10k_protocol/sequential_protocol  -> synthetic_train_10k.jsonl (+ select_synthetic.py,
  selection_policy.json, manifest.sha256, labels.json)
* siglip_shared_real_protocol/real-data-protocol   -> real_manifest.jsonl + load_real_protocol.py
  (+ SHA256SUMS.json, protocol.json, labels.json)
* Synthetic validation = the ORIGINAL synthetic `val` partition (1,858) read from misviz_synth.json in
  its original order, as both package READMEs instruct; cross-checked against Letizia's run copy.

Image IDs / filenames only locate pixels. They are never model inputs.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def encode_targets(records, categories) -> np.ndarray:
    index = {c: i for i, c in enumerate(categories)}
    y = np.zeros((len(records), 1 + len(categories)), np.float32)
    for i, r in enumerate(records):
        labels = list(r["misleader"] or [])
        unknown = set(labels) - set(index)
        if unknown:
            raise ValueError(f"{r['image_id']}: unknown labels {unknown}")
        for lab in labels:
            y[i, 1 + index[lab]] = 1.0
        y[i, 0] = float(r["is_misleading"])
    if not np.array_equal(y[:, 0] > 0, y[:, 1:].any(axis=1)):
        raise ValueError("is_misleading disagrees with the issue labels")
    return y


@dataclass
class Split:
    """One ordered partition: `ids` order == `targets` row order == prediction order."""
    name: str
    domain: str
    records: list
    categories: list
    ids: list = field(init=False)
    targets: np.ndarray = field(init=False)   # [N,13]: col 0 binary, cols 1..12 categories

    def __post_init__(self):
        self.ids = [r["image_id"] for r in self.records]
        self.targets = encode_targets(self.records, self.categories)

    def __len__(self):
        return len(self.records)

    @property
    def ids_sha256(self):
        return hashlib.sha256(json.dumps(self.ids, ensure_ascii=False).encode()).hexdigest()

    @property
    def targets_sha256(self):
        return hashlib.sha256(np.ascontiguousarray(self.targets, dtype=np.float32).tobytes()).hexdigest()

    def identity(self) -> dict:
        return dict(name=self.name, domain=self.domain, n=len(self), ids_sha256=self.ids_sha256,
                    targets_sha256=self.targets_sha256, misleading=int(self.targets[:, 0].sum()))


class Protocol:
    def __init__(self, config: dict, regenerate_synthetic: bool = True, log=print):
        self.cfg, self.log = config, log
        p, paths = config["protocol"], config["paths"]
        self.categories = list(config["categories"])
        self.checks: dict = {}
        syn_pkg = Path(paths["protocol_dir"]) / p["synthetic_package"]
        real_pkg = Path(paths["protocol_dir"]) / p["real_package"]
        self.syn_pkg, self.real_pkg = syn_pkg, real_pkg

        # ---- label order (both packages) ------------------------------------------------------
        for pkg in (syn_pkg, real_pkg):
            self._check(f"label_order_{pkg.name}", json.loads((pkg / "labels.json").read_text()) == self.categories)

        # ---- synthetic package integrity + reuse of its own selection ------------------------
        man = syn_pkg / "manifests" / "synthetic_train_10k.jsonl"
        expected = (syn_pkg / "manifests" / "manifest.sha256").read_text().split()[0]
        policy = json.loads((syn_pkg / "selection_policy.json").read_text())
        h = sha256_file(man)
        self._check("synthetic_manifest_sha256_matches_package", h == expected)
        self._check("synthetic_manifest_sha256_matches_policy", h == policy["expected_manifest_sha256"])
        self._check("synthetic_manifest_sha256_matches_task", h == p["synthetic_train_sha256"])
        if regenerate_synthetic:
            with tempfile.TemporaryDirectory() as tmp:
                r = subprocess.run([sys.executable, str(syn_pkg / "select_synthetic.py"), "--metadata", paths["synthetic_metadata_json"],
                                    "--policy", str(syn_pkg / "selection_policy.json"), "--output", tmp], capture_output=True, text=True)
                self._check("select_synthetic_regenerates_identical_manifest",
                            r.returncode == 0 and sha256_file(Path(tmp) / "synthetic_train_10k.jsonl") == h, r.stderr[-300:])

        # ---- real package: official loader (checks SHA256SUMS, membership, annotations) -------
        sums = json.loads((real_pkg / "SHA256SUMS.json").read_text())
        for name, digest in sums.items():
            self._check(f"real_package_{name}_sha256", sha256_file(real_pkg / name) == digest)
        self._check("real_manifest_sha256_matches_task", sums["real_manifest.jsonl"] == p["real_manifest_sha256"])
        sys.path.insert(0, str(real_pkg))
        import load_real_protocol as official
        self.official_real = official.load_protocol(real_pkg, paths["real_hf_dataset"])
        self.real_dataset = self.official_real["raw"]
        self._check("official_loader_labels", self.official_real["labels"] == self.categories)

        # ---- build ordered partitions -----------------------------------------------------------
        meta = json.loads(Path(paths["synthetic_metadata_json"]).read_text())
        self.synthetic_meta = {r["image_path"]: r for r in meta}
        syn_val = [{"image_id": r["image_path"], "is_misleading": int(bool(r["misleader"])), "misleader": list(r["misleader"]),
                    "source": "synthetic", "split": "validation", "original_split": "val"} for r in meta if r["split"] == "val"]
        real_frames = self.official_real["frames"]
        to_records = lambda fr: [{**row, "misleader": list(row["misleader"])} for row in fr.to_dict("records")]
        self.splits = {
            "synthetic_train": Split("synthetic_train", "synthetic", read_jsonl(man), self.categories),
            "synthetic_validation": Split("synthetic_validation", "synthetic", syn_val, self.categories),
            "real_train": Split("real_train", "real", to_records(real_frames["train"]), self.categories),
            "real_validation": Split("real_validation", "real", to_records(real_frames["validation"]), self.categories),
            "real_test": Split("real_test", "real", to_records(real_frames["test"]), self.categories),
        }
        # targets must equal the official loader's targets, row for row
        for k, s in (("train", "real_train"), ("validation", "real_validation"), ("test", "real_test")):
            t = self.official_real["targets"][k]
            self._check(f"{s}_targets_equal_official_loader",
                        np.array_equal(self.splits[s].targets, np.concatenate([t["binary"], t["issues"]], axis=1)))
        self._verify(p["expected"], policy, paths)

    def _check(self, name, ok, detail=None):
        self.checks[name] = {"ok": bool(ok), **({"detail": detail} if detail else {})}
        if not ok:
            raise AssertionError(f"Protocol check failed: {name} {detail or ''}")

    def __getitem__(self, name) -> Split:
        return self.splits[name]

    def _verify(self, exp, policy, paths):
        s = self.splits
        n = {k: len(v) for k, v in s.items()}
        self._check("sizes", n == {"synthetic_train": exp["synthetic_train"], "synthetic_validation": exp["synthetic_validation"],
                                   "real_train": exp["real_train"], "real_validation": exp["real_validation"], "real_test": exp["real_test"]}, n)
        st = s["synthetic_train"]
        mis = int(st.targets[:, 0].sum())
        self._check("synthetic_train_6116_misleading_3884_clean", (mis, len(st) - mis) == (exp["synthetic_train_misleading"], exp["synthetic_train_clean"]))
        self._check("synthetic_train_all_12_categories", bool((st.targets[:, 1:].sum(0) > 0).all()))
        self._check("synthetic_train_original_split_train", all(r.get("original_split") == "train" for r in st.records))
        self._check("synthetic_train_no_policy_exclusions", not set(st.ids) & set(policy.get("excluded_duplicate_ids", [])))
        for k, v in s.items():
            self._check(f"{k}_unique_ids", len(set(v.ids)) == len(v))
        self._check("synthetic_train_validation_disjoint", not set(s["synthetic_train"].ids) & set(s["synthetic_validation"].ids))
        tr, va, te = (set(s[k].ids) for k in ("real_train", "real_validation", "real_test"))
        self._check("real_train_validation_test_disjoint", not (tr & va or tr & te or va & te))
        for ex in exp["excluded_real_ids"]:
            self._check(f"excluded_{ex}", ex not in tr | va | te)
        meta = self.synthetic_meta
        for k in ("synthetic_train", "synthetic_validation"):
            sp = s[k]
            self._check(f"{k}_labels_match_original_metadata",
                        all(sorted(meta[r["image_id"]]["misleader"]) == sorted(r["misleader"]) for r in sp.records))
            root = Path(paths["synthetic_image_root"])
            missing = [i for i in sp.ids if not (root / i).is_file()]
            self._check(f"{k}_image_files_exist", not missing, missing[:3])
        cross = Path(paths["protocol_dir"]) / "drive_crosscheck" / "synthetic" / "synthetic_validation.jsonl"
        if cross.exists():
            self._check("synthetic_validation_equals_letizia_run_copy", set(r["image_id"] for r in read_jsonl(cross)) == set(s["synthetic_validation"].ids))

    def summary(self) -> dict:
        ident = {k: v.identity() for k, v in self.splits.items()}
        return {"packages": {"synthetic": str(self.syn_pkg), "real": str(self.real_pkg)},
                "splits": ident, "categories": self.categories,
                "checks_passed": sum(c["ok"] for c in self.checks.values()), "checks_total": len(self.checks),
                "protocol_identity_sha256": sha256_json(ident | {"categories": self.categories})}

    def category_table(self):
        import pandas as pd
        rows = []
        for k, v in self.splits.items():
            pos = v.targets[:, 0] > 0
            k_lab = v.targets[:, 1:].sum(1)
            row = {"split": k, "images": len(v), "misleading": int(pos.sum()), "clean": int((~pos).sum()),
                   "multi_label": int((k_lab >= 2).sum()), "exactly_two_labels": int((k_lab == 2).sum())}
            row.update({c: int(v.targets[:, 1 + j].sum()) for j, c in enumerate(self.categories)})
            rows.append(row)
        return pd.DataFrame(rows).set_index("split")

    def check_assert_counts_before_training(self, train_name, val_name, n_train_seen, n_val_seen):
        assert n_train_seen == len(self.splits[train_name]), (train_name, n_train_seen)
        assert n_val_seen == len(self.splits[val_name]), (val_name, n_val_seen)
