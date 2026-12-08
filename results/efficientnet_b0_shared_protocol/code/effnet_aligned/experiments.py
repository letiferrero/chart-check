"""Experiment orchestration: C (sequential) -> B (real-only) -> A (derived from C, no training).

Switches (all default to the safe value in the notebooks):
  run_training     False -> only restore COMPLETE phases; never trains, never writes checkpoints.
  build_cache      False -> fail loudly if the local image cache is missing.
  run_test         False -> never touches the real test partition.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .evaluation import category_analysis, predict_split, write_report
from .model import backbone_of, build_model, describe
from .preprocessing import ImageCache, preprocessing_identity
from .protocol import Protocol, sha256_json
from .storage import CloudBackup, atomic_write_json, sha256_file
from .train import PhaseRunner, predict_logits, software_versions, weights_fingerprint


def load_config(path) -> dict:
    return json.loads(Path(path).read_text())


class Workspace:
    def __init__(self, config_path, backup=True, log=print, regenerate_synthetic=True):
        self.cfg = load_config(config_path)
        self.config_path = Path(config_path)
        self.log = log
        self.run_dir = Path(self.cfg["paths"]["runs_dir"]) / self.cfg["run_id"]
        self.protocol = Protocol(self.cfg, regenerate_synthetic=regenerate_synthetic, log=log)
        self.cache = ImageCache(self.cfg["paths"]["local_cache_dir"], self.cfg)
        self.backup = CloudBackup(self.run_dir, f"{self.cfg['paths']['cloud_backup_prefix']}/{self.cfg['run_id']}",
                                  enabled=self.cfg["backup"]["enabled"], retries=self.cfg["backup"]["retries"], log=log) if backup else None
        self.runner = PhaseRunner(self.cfg, self.protocol, backup=self.backup, log=log)
        self._imagenet_fp = None

    # ---- run folder + provenance -------------------------------------------------------------
    def init_run_dir(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        prov = self.run_dir / "provenance.json"
        current = {"config": self.cfg, "config_sha256": sha256_file(self.config_path), "protocol": self.protocol.summary(),
                   "preprocessing": preprocessing_identity()}
        if prov.exists():
            old = json.loads(prov.read_text())
            if old["config_sha256"] != current["config_sha256"] or old["protocol"]["protocol_identity_sha256"] != current["protocol"]["protocol_identity_sha256"] \
                    or old["preprocessing"] != current["preprocessing"]:
                raise RuntimeError(f"{self.run_dir} was created with a different config/protocol/preprocessing. Use a new run_id.")
        else:
            atomic_write_json(prov, current | {"software": software_versions()})
        if self.backup:
            self.backup.enqueue(prov)

    # ---- data ----------------------------------------------------------------------------------
    def images(self, split_name, build_cache=False):
        return self.cache.load(self.protocol[split_name], self.protocol, build_if_missing=build_cache, log=self.log)

    def imagenet_fingerprint(self):
        if self._imagenet_fp is None:
            m, _, _ = build_model(weights="imagenet", seed=self.cfg["training"]["seed"])
            self._imagenet_fp = weights_fingerprint(backbone_of(m))
            del m
        return self._imagenet_fp

    def frozen_features(self, feature_model, split_name, build_cache=False):
        """Pooled features of the ORIGINAL ImageNet backbone (inference mode). Valid for head warm-up only."""
        fp = weights_fingerprint(backbone_of(feature_model))
        if fp != self.imagenet_fingerprint():
            raise RuntimeError("Feature cache requested for a backbone that is not the original ImageNet backbone.")
        split = self.protocol[split_name]
        key = sha256_json({"ids": split.ids_sha256, "prep": preprocessing_identity(), "backbone": fp})[:16]
        path = Path(self.cfg["paths"]["local_cache_dir"]) / f"features_{split_name}__{key}.npy"
        if path.exists():
            f = np.load(path)
            assert f.shape == (len(split), 1280)
            return f
        imgs = self.images(split_name, build_cache)
        feats = []
        for i in range(0, len(imgs), 64):
            feats.append(feature_model(np.asarray(imgs[i:i + 64]).astype(np.float32), training=False).numpy())
        f = np.concatenate(feats).astype(np.float32)
        tmp = path.with_name(path.name + ".tmp.npy"); np.save(tmp, f); tmp.replace(path)
        return f

    # ---- generic experiment driver --------------------------------------------------------------
    def _run_phases(self, exp_key, exp_dirname, run_training, build_cache, max_epochs=None):
        exp = self.cfg["experiments"][exp_key]
        exp_dir = self.run_dir / exp_dirname
        model, head_model, feature_model = build_model(weights="imagenet", seed=self.cfg["training"]["seed"])
        results = {}
        prev_best = None
        for idx, ph in enumerate(exp["phases"]):
            pdir = exp_dir / ph["name"]
            complete = (pdir / "COMPLETE.json").exists()
            resuming = (pdir / "latest_state.json").exists() and not complete
            if ph["init"] == "imagenet":
                fp = weights_fingerprint(backbone_of(model))
                if fp != self.imagenet_fingerprint():
                    raise RuntimeError(f"{exp_key}/{ph['name']} must start from the original ImageNet backbone.")
                init = {"type": "imagenet", "backbone_fingerprint": fp, "heads": f"fresh Keras default init, seed {self.cfg['training']['seed']}",
                        "loads_any_checkpoint": False}
            else:
                prev_info = results[exp["phases"][idx - 1]["name"]]
                prev_best = exp_dir / exp["phases"][idx - 1]["name"] / "best_primary.weights.h5"
                if sha256_file(prev_best) != prev_info["best_primary_sha256"]:
                    raise RuntimeError(f"{prev_best} hash mismatch")
                init = {"type": "previous_phase_primary", "path": str(prev_best), "sha256": prev_info["best_primary_sha256"],
                        "selected_epoch": prev_info["best_epoch"], "retains": "both heads + all backbone weights"}
                if not complete and not resuming:
                    model.load_weights(str(prev_best))
                    if weights_fingerprint(model) != prev_info["selected_weights_fingerprint"]:
                        raise RuntimeError("Loaded weights differ from the previous phase's selected weights.")
            if ph["kind"] == "head_warmup" and not complete:
                tx = self.frozen_features(feature_model, ph["train"], build_cache)
                vx = self.frozen_features(feature_model, ph["validation"], build_cache)
            elif not complete:
                tx, vx = self.images(ph["train"], build_cache), self.images(ph["validation"], build_cache)
            else:
                tx = vx = None
            if complete:
                tx = np.zeros((len(self.protocol[ph["train"]]), 1), np.float32); vx = np.zeros((len(self.protocol[ph["validation"]]), 1), np.float32)
            if run_training:
                self.init_run_dir()
            results[ph["name"]] = self.runner.run_phase(model=model, head_model=head_model, phase=ph, phase_index=idx, exp_dir=exp_dir,
                                                        train_x=tx, val_x=vx, init_source=init, run_training=run_training,
                                                        max_epochs=max_epochs)
        if self.backup:
            self.backup.wait(timeout=600)
        return model, results

    PHASES = {"C": ("sequential", ["synthetic_head_warmup", "synthetic_adaptation", "real_adaptation"]),
              "B": ("real_only", ["head_warmup", "real_adaptation"])}

    def status(self, experiment) -> dict:
        """Per phase: COMPLETE / in progress (resumable, last epoch) / not started. Reads files only."""
        d, phases = self.PHASES[experiment]
        out = {}
        for ph in phases:
            p = self.run_dir / d / ph
            if (p / "COMPLETE.json").exists():
                i = json.loads((p / "COMPLETE.json").read_text())
                out[ph] = f"COMPLETE (best epoch {i['best_epoch']}, val binary macro-F1 {i['best_score']:.4f}, {i['epochs_completed']} epochs)"
            elif (p / "latest_state.json").exists():
                st = json.loads((p / "latest_state.json").read_text())
                out[ph] = f"IN PROGRESS / resumable after epoch {st['epoch']} (best {st['best_score']:.4f} @ {st['best_epoch']})"
            else:
                out[ph] = "not started"
        return out

    def is_complete(self, experiment) -> bool:
        return all(v.startswith("COMPLETE") for v in self.status(experiment).values())

    def run_C(self, run_training=False, build_cache=False):
        return self._run_phases("C_sequential", "sequential", run_training, build_cache)

    def run_B(self, run_training=False, build_cache=False):
        return self._run_phases("B_real_only", "real_only", run_training, build_cache)

    # ---- evaluation -------------------------------------------------------------------------------
    def evaluate(self, experiment: str, run_test=False, build_cache=False, checkpoint_kind="primary"):
        """experiment in {'C','B','A'}; test is touched only when run_test=True AND selection is complete."""
        exp_map = {"C": ("sequential", "real_adaptation", ["synthetic_head_warmup", "synthetic_adaptation", "real_adaptation"]),
                   "B": ("real_only", "real_adaptation", ["head_warmup", "real_adaptation"]),
                   "A": ("sequential", "synthetic_adaptation", ["synthetic_head_warmup", "synthetic_adaptation"])}
        exp_dirname, final_phase, required = exp_map[experiment]
        exp_dir = self.run_dir / exp_dirname
        for ph in required:
            if not (exp_dir / ph / "COMPLETE.json").exists():
                raise RuntimeError(f"{experiment}: phase {ph} is not COMPLETE; checkpoint selection must finish before evaluation.")
        info = json.loads((exp_dir / final_phase / "COMPLETE.json").read_text())
        assert checkpoint_kind in ("primary", "secondary")
        if checkpoint_kind == "primary":
            ckpt = exp_dir / final_phase / "best_primary.weights.h5"
            assert sha256_file(ckpt) == info["best_primary_sha256"]
        else:   # SECONDARY analysis only: category-selected on validation; never substituted for the primary row
            ckpt = exp_dir / final_phase / "best_category.weights.h5"
            assert sha256_file(ckpt) == info["best_category_sha256"]
        out_name = {"C": "sequential/evaluation", "B": "real_only/evaluation", "A": "synthetic_only/evaluation"}[experiment]
        if checkpoint_kind == "secondary":
            out_name += "_SECONDARY_category_selected"
        out = self.run_dir / out_name
        out.mkdir(parents=True, exist_ok=True)
        model, _, _ = build_model(weights="imagenet", seed=self.cfg["training"]["seed"])
        cats = self.protocol.categories
        reports = {}
        val_split = "synthetic_validation" if experiment == "A" else "real_validation"
        splits = [val_split] + (["real_test"] if run_test else [])
        for s in splits:
            pred = predict_split(model, ckpt, self.protocol[s], self.images(s, build_cache), out, cats, log=self.log)
            reports[s] = write_report(pred, out, s, cats)
            if s == "real_test":
                ca = category_analysis(pred, reports[s], cats)
                ca["per_category"].to_csv(out / "category_analysis_real_test.csv", index=False)
                atomic_write_json(out / "category_analysis_real_test.json", {k: v for k, v in ca.items() if k != "per_category"})
                reports["category_analysis"] = ca
        atomic_write_json(out / "evaluated_checkpoint.json", {"experiment": experiment, "checkpoint": str(ckpt), "sha256": sha256_file(ckpt),
                                                              "selected_epoch": info["best_epoch"] if checkpoint_kind == "primary" else info["best_category_epoch"],
                                                              "selection": "validation binary macro-F1 (PRIMARY)" if checkpoint_kind == "primary"
                                                              else "validation conditional category macro-F1 (SECONDARY analysis only)",
                                                              "test_evaluated": run_test})
        if self.backup:
            for f in out.glob("*"):
                self.backup.enqueue(f)
            self.backup.wait(timeout=300)
        return reports, info
