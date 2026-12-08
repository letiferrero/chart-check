"""One training phase = fixed trainability + fresh optimizer + validation-only checkpoint selection.

Per epoch (in this order, inside the loop -- no Keras callbacks are involved, so there is no
callback-ordering hazard):
  1. train one pass over the shuffled training split (final partial batch included);
  2. predict the stage's validation split IN ORDER, apply sigmoid once, threshold 0.5;
  3. binary macro-F1 over labels [0,1] -> strict improvement saves best_primary + resets `stale`;
  4. conditional category macro-F1 -> best_category (secondary; never touches `stale`);
  5. save latest (weights + optimizer + state) atomically, write the per-epoch JSON;
  6. stop after `patience` consecutive non-improving epochs (max epochs per phase).
Epoch 0 evaluates the incoming weights; if no epoch beats them, the phase keeps them.
At the end the best_primary weights are restored into the model before anything else happens.
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

from . import metrics as M
from .losses import joint_loss_parts
from .model import backbone_of, describe, imagenet_weights_identity, set_phase
from .storage import atomic_save_npz, atomic_save_weights, atomic_write_json, sha256_file


def weights_fingerprint(layer_or_model) -> str:
    import hashlib
    h = hashlib.sha256()
    # Shapes + values in variable order. Paths are deliberately excluded: Keras auto-numbers some
    # layer names (e.g. normalization_1, rescaling_2) when several models exist in one session.
    for w in layer_or_model.weights:
        h.update(str(tuple(w.shape)).encode())
        h.update(np.ascontiguousarray(w.numpy()).tobytes())
    return h.hexdigest()


def software_versions() -> dict:
    import keras, tensorflow as tf, sklearn, PIL
    gpus = tf.config.list_physical_devices("GPU")
    info = {"python": platform.python_version(), "tensorflow": tf.__version__, "keras": keras.__version__,
            "numpy": np.__version__, "sklearn": sklearn.__version__, "pillow": PIL.__version__,
            "gpus": [g.name for g in gpus]}
    try:
        import subprocess
        info["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                            capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    return info


def predict_logits(model, x, batch_size=64) -> np.ndarray:
    """Ordered inference (training=False). x: uint8 images [N,224,224,3] or float features [N,1280]."""
    import tensorflow as tf
    out = []
    for i in range(0, len(x), batch_size):
        xb = np.asarray(x[i:i + batch_size])
        xb = tf.convert_to_tensor(xb.astype(np.float32) if xb.dtype == np.uint8 else xb)
        out.append(model(xb, training=False).numpy())
    logits = np.concatenate(out).astype(np.float64)
    assert logits.shape == (len(x), 13) and np.isfinite(logits).all()
    return logits


def _save_optimizer(opt, path):
    arrays = {f"v{i:04d}": v.numpy() for i, v in enumerate(opt.variables)}
    paths = [v.path for v in opt.variables]
    atomic_save_npz(path, **arrays)
    return paths


def _strip_opt_name(p):
    """Keras auto-numbers optimizer names (adam, adam_1, ...); compare layouts without that prefix."""
    return p.split("/", 1)[1] if "/" in p else p


def _restore_optimizer(opt, trainable_vars, path, expected_paths):
    opt.build(trainable_vars)
    paths = [_strip_opt_name(v.path) for v in opt.variables]
    if paths != [_strip_opt_name(p) for p in expected_paths]:
        raise RuntimeError("Optimizer variable layout differs from the saved one; refusing to resume.")
    with np.load(path) as z:
        for i, v in enumerate(opt.variables):
            a = z[f"v{i:04d}"]
            if tuple(a.shape) != tuple(v.shape):
                raise RuntimeError(f"Optimizer variable shape mismatch at {v.path}; refusing to resume.")
            v.assign(a)


class PhaseRunner:
    def __init__(self, cfg: dict, protocol, backup=None, log=print):
        self.cfg = cfg
        self.protocol = protocol
        self.backup = backup
        self.log = log
        self.tr = cfg["training"]

    # --------------------------------------------------------------------------------------
    def run_phase(self, *, model, head_model, phase: dict, phase_index: int, exp_dir: Path, train_x, val_x,
                  init_source: dict, run_training: bool, max_epochs=None, smoke=False) -> dict:
        import keras
        import tensorflow as tf

        name, kind = phase["name"], phase["kind"]
        pdir = Path(exp_dir) / name
        complete = pdir / "COMPLETE.json"
        train_split, val_split = self.protocol[phase["train"]], self.protocol[phase["validation"]]
        ytr, yva = train_split.targets, val_split.targets

        # ---- restore-only path: never retrain or overwrite a completed phase ---------------
        if complete.exists():
            info = json.loads(complete.read_text())
            best = pdir / "best_primary.weights.h5"
            if sha256_file(best) != info["best_primary_sha256"]:
                raise RuntimeError(f"{best} hash differs from COMPLETE.json; refusing to use it.")
            set_phase(model, kind)
            model.load_weights(str(best))
            self.log(f"[{name}] COMPLETE -> restored best_primary (epoch {info['best_epoch']}, "
                     f"val binary macro-F1 {info['best_score']:.4f}); no training.")
            return info
        if not run_training:
            raise RuntimeError(f"[{name}] not complete and RUN_TRAINING is False. Nothing was trained or written.")

        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "epochs").mkdir(exist_ok=True)

        # ---- trainability, data and count checks immediately before training --------------
        arch = set_phase(model, kind)
        net = head_model if kind == "head_warmup" else model
        assert len(train_x) == len(ytr) and len(val_x) == len(yva)
        self.protocol.check_assert_counts_before_training(phase["train"], phase["validation"], len(train_x), len(val_x))
        if kind == "head_warmup":
            assert train_x.ndim == 2 and val_x.ndim == 2, "head warm-up must use cached frozen features"
        else:
            assert train_x.shape[1:] == (224, 224, 3) and train_x.dtype == np.uint8, "fine-tuning must use images"

        spec = self.tr["phases"][kind]
        lr, bs = spec["learning_rate"], spec["batch_size"]
        seed = self.tr["seed"]
        max_epochs = max_epochs or self.tr["max_epochs_per_phase"]
        patience = self.tr["patience"]
        thr = self.tr["threshold"]
        optimizer = keras.optimizers.Adam(learning_rate=lr)   # fresh optimizer for every phase
        tvars = net.trainable_variables

        @tf.function(reduce_retracing=True)
        def train_step(x, y):
            with tf.GradientTape() as tape:
                logits = net(tf.cast(x, tf.float32), training=True)
                b, c = joint_loss_parts(y, logits)
                loss = b + c
            grads = tape.gradient(loss, tvars)
            missing = [v.path for v, g in zip(tvars, grads) if g is None]   # checked at trace time
            if missing:
                raise RuntimeError(f"No gradient for trainable variables: {missing[:5]}")
            optimizer.apply_gradients(zip(grads, tvars))
            return b, c

        state_path, latest_w, latest_opt = pdir / "latest_state.json", pdir / "latest.weights.h5", pdir / "latest_optimizer.npz"
        phase_info = {
            "experiment_dir": str(exp_dir), "phase": name, "kind": kind, "phase_index": phase_index,
            "train_split": train_split.identity(), "validation_split": val_split.identity(),
            "init_source": init_source, "architecture": arch,
            "optimizer": {"name": "Adam", "learning_rate": lr, "effective_rates": {"all_trainable_params": lr},
                          "differential_learning_rates": False, "reinitialised_at_phase_start": True,
                          "beta_1": float(optimizer.beta_1), "beta_2": float(optimizer.beta_2), "epsilon": float(optimizer.epsilon)},
            "batch_size": bs, "gradient_accumulation": 1, "max_epochs": max_epochs, "patience": patience, "threshold": thr,
            "selection": self.tr["primary_selection_metric"], "secondary": self.tr["secondary_selection_metric"],
            "shuffle": self.tr["shuffle"], "loss": self.cfg["objective"]["loss"],
            "imagenet_weights": imagenet_weights_identity(), "software": software_versions(),
            "preprocessing": self.cfg["preprocessing"]["name"],
            "uses_cached_frozen_features": kind == "head_warmup", "smoke_test": smoke,
        }

        # ---- resume or start ---------------------------------------------------------------
        if state_path.exists():
            st = json.loads(state_path.read_text())
            model.load_weights(str(latest_w))
            if sha256_file(latest_w) != st["latest_weights_sha256"]:
                raise RuntimeError("latest weights hash mismatch; refusing to resume")
            _restore_optimizer(optimizer, tvars, latest_opt, st["optimizer_variable_paths"])
            self.log(f"[{name}] RESUMING after epoch {st['epoch']} (best {st['best_score']:.4f} @ {st['best_epoch']}, stale {st['stale']})")
        else:
            atomic_write_json(pdir / "phase_info.json", phase_info)
            v0 = M.selection_scores(yva, predict_logits(net, val_x), thr)
            sha0 = atomic_save_weights(model, pdir / "best_primary.weights.h5")
            atomic_save_weights(model, pdir / "best_category.weights.h5")
            st = {"epoch": 0, "best_score": v0["binary_macro_f1"], "best_epoch": 0, "best_primary_sha256": sha0,
                  "best_category_score": v0["category_macro_f1_conditional"], "best_category_epoch": 0,
                  "stale": 0, "history": [{"epoch": 0, **{f"val_{k}": v for k, v in v0.items()}}], "wall_seconds": 0.0,
                  "initial_weights_fingerprint": weights_fingerprint(model)}
            self.log(f"[{name}] epoch 0 (incoming weights): val binary macro-F1 {v0['binary_macro_f1']:.4f} | "
                     f"cat macro-F1 {v0['category_macro_f1_conditional']:.4f}")

        # ---- epochs ------------------------------------------------------------------------
        n = len(train_x)
        for epoch in range(st["epoch"] + 1, max_epochs + 1):
            if st["stale"] >= patience:
                break
            t0 = time.time()
            keras.utils.set_random_seed(seed * 1000 + phase_index * 100 + epoch)   # dropout RNG reproducible per epoch
            perm = np.random.default_rng(seed + 1000 * phase_index + epoch).permutation(n)
            sb = sc = 0.0
            for i in range(0, n, bs):                                              # final partial batch included
                idx = perm[i:i + bs]
                b, c = train_step(np.asarray(train_x[idx]), ytr[idx])
                sb += float(b) * len(idx); sc += float(c) * len(idx)
            if not (np.isfinite(sb) and np.isfinite(sc)):
                raise FloatingPointError(f"[{name}] non-finite training loss at epoch {epoch}")
            t_train = time.time() - t0
            logits = predict_logits(net, val_x)
            sel = M.selection_scores(yva, logits, thr)
            vb, vc = joint_loss_parts(yva, logits)
            improved = sel["binary_macro_f1"] > st["best_score"]
            if improved:
                st.update(best_score=sel["binary_macro_f1"], best_epoch=epoch, stale=0,
                          best_primary_sha256=atomic_save_weights(model, pdir / "best_primary.weights.h5"))
            else:
                st["stale"] += 1
            if sel["category_macro_f1_conditional"] > st["best_category_score"]:
                st.update(best_category_score=sel["category_macro_f1_conditional"], best_category_epoch=epoch)
                atomic_save_weights(model, pdir / "best_category.weights.h5")
            row = {"epoch": epoch, "train_binary_bce": sb / n, "train_category_bce_conditional": sc / n,
                   "val_binary_bce": float(vb), "val_category_bce_conditional": float(vc),
                   **{f"val_{k}": v for k, v in sel.items()}, "primary_improved": improved, "stale": st["stale"],
                   "seconds_train": round(t_train, 1), "seconds_total": round(time.time() - t0, 1)}
            st["history"].append(row)
            st["epoch"] = epoch
            st["wall_seconds"] += time.time() - t0
            atomic_write_json(pdir / "epochs" / f"epoch_{epoch:03d}_validation.json",
                              {"epoch": epoch, "report": M.evaluate(yva, M.sigmoid(logits), self.protocol.categories, thr)})
            st["latest_weights_sha256"] = atomic_save_weights(model, latest_w)
            st["optimizer_variable_paths"] = _save_optimizer(optimizer, latest_opt)
            atomic_write_json(state_path, st)
            self.log(f"[{name}] epoch {epoch:02d}/{max_epochs} train bce {sb/n:.4f}+{sc/n:.4f} | val binary macro-F1 "
                     f"{sel['binary_macro_f1']:.4f} cat macro-F1 {sel['category_macro_f1_conditional']:.4f} | "
                     f"best {st['best_score']:.4f}@{st['best_epoch']} stale {st['stale']}/{patience} | {row['seconds_total']:.0f}s")
            if self.backup:
                for f in (state_path, latest_w, latest_opt, pdir / "best_primary.weights.h5"):
                    self.backup.enqueue(f)

        # ---- finish: restore best primary, record, back up ---------------------------------
        best = pdir / "best_primary.weights.h5"
        assert sha256_file(best) == st["best_primary_sha256"]
        model.load_weights(str(best))
        import pandas as pd
        pd.DataFrame(st["history"]).to_csv(pdir / "history.csv", index=False)
        stop = "early_stopping" if st["stale"] >= patience else "max_epochs"
        info = {"phase": name, "kind": kind, "best_epoch": st["best_epoch"], "best_score": st["best_score"],
                "best_primary_sha256": st["best_primary_sha256"], "best_category_epoch": st["best_category_epoch"],
                "best_category_score": st["best_category_score"],
                "best_category_sha256": sha256_file(pdir / "best_category.weights.h5"),
                "epochs_completed": st["epoch"], "stop_reason": stop, "wall_seconds": round(st["wall_seconds"], 1),
                "hardware": phase_info["software"].get("nvidia_smi"), "smoke_test": smoke,
                "train_split": train_split.identity(), "validation_split": val_split.identity(),
                "init_source": init_source, "architecture": arch,
                "selected_weights_fingerprint": weights_fingerprint(model)}
        if not smoke:
            atomic_write_json(complete, info)
        if self.backup:
            for f in sorted(pdir.glob("*")):
                if f.is_file():
                    self.backup.enqueue(f)
        self.log(f"[{name}] done: best epoch {st['best_epoch']} (val binary macro-F1 {st['best_score']:.4f}); "
                 f"{st['epoch']} epochs, {stop}, {st['wall_seconds']/60:.1f} min")
        return info


def assert_backbone_is_imagenet(model, reference_fingerprint: str):
    fp = weights_fingerprint(backbone_of(model))
    if fp != reference_fingerprint:
        raise RuntimeError("Backbone weights are not the original ImageNet weights.")
    return fp
