"""Download the data and re-train the nine models (only when asked to).

Everything is written under runs/ (CHART_CHECK_RUNS), never into the bucket or
over the recorded results. Each family is trained with its own recorded code:

- CNN from scratch: chart_check_experiments.cnn (Diogo Borges's recipe);
- EfficientNet-B0: results/efficientnet_b0_shared_protocol/code/effnet_aligned,
  with a copy of configs/aligned_v1.json pointing at local paths and with the
  Cloud backup switched off;
- SigLIP: notebooks/siglip_review/recorded_source, run through siglip_runner.

GPU needed: EfficientNet (TensorFlow) and SigLIP (PyTorch, CUDA required by the
scripts) are impractical on a CPU; the CNN runs on a CPU but takes hours.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import protocol as P
from .registry import REPO

RUNS = Path(os.environ.get("CHART_CHECK_RUNS", REPO / "runs"))
EFFNET_CODE = REPO / "results" / "efficientnet_b0_shared_protocol" / "code"
EFFNET_CONFIG = REPO / "results" / "efficientnet_b0_shared_protocol" / "configs" / "aligned_v1.json"


def _run(command, cwd=REPO, env=None):
    print("$", " ".join(map(str, command)), flush=True)
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(REPO / "experiments"), str(REPO / "src"), os.environ.get("PYTHONPATH", "")]), **(env or {}))
    subprocess.run(list(map(str, command)), cwd=cwd, env=environment, check=True)


# ---- data ----------------------------------------------------------------------------------

def download_real():
    """Misviz real charts from Hugging Face (gated: accept the terms, then `hf auth login`)."""
    _run([sys.executable, "scripts/download_real.py"])


def download_synthetic():
    """Misviz-synth from TU Darmstadt (about 5 GB to download, 22 GB free space while extracting)."""
    _run([sys.executable, "scripts/download_synthetic.py"])


def data_status():
    real = P.REAL_DATA.exists()
    synthetic = (P.SYNTHETIC_DATA / "misviz_synth.json").exists()
    missing = 0
    if synthetic:
        ids = list(P.synthetic_train().image_id) + list(P.synthetic_validation().image_id)
        missing = sum(not (P.SYNTHETIC_DATA / i).is_file() for i in ids)
    return {"real data": str(P.REAL_DATA) if real else "missing",
            "synthetic data": str(P.SYNTHETIC_DATA) if synthetic else "missing",
            "synthetic images of the protocol missing": missing if synthetic else "-"}


# ---- CNN from scratch ------------------------------------------------------------------------

def _real_arrays(split):
    from .inference import prepare_cnn
    frame = P.real_manifest().query("split == @split")
    images = np.stack([prepare_cnn(image) for _, image in P.real_images(split)])
    return images, P.targets(frame)


def _synthetic_loaders(frame):
    from PIL import Image
    from .inference import prepare_cnn

    def loader(image_id):
        def load():
            with Image.open(P.SYNTHETIC_DATA / image_id) as image:
                return prepare_cnn(image)
        return load
    return [loader(i) for i in frame.image_id], P.targets(frame)


def train_cnn(regime, max_epochs=None):
    """Train CNN A, B or C into runs/cnn/<regime>/ and save its real-test predictions."""
    from . import cnn
    epochs = {} if max_epochs is None else {"max_epochs": max_epochs}
    out = RUNS / "cnn" / regime
    real_train, real_validation = _real_arrays("train"), _real_arrays("validation")
    model = cnn.build_model()
    if regime in ("A", "C"):
        stage1 = RUNS / "cnn" / "A"
        if regime == "A" or not (stage1 / "best_binary.weights.h5").exists():
            cnn.train(model, *_synthetic_loaders(P.synthetic_train()), *_synthetic_loaders(P.synthetic_validation()),
                      cnn.LEARNING_RATES["synthetic"], stage1, **epochs)
        else:
            model.load_weights(stage1 / "best_binary.weights.h5")
        if regime == "C":
            cnn.train(model, *real_train, *real_validation, cnn.LEARNING_RATES["real_after_synthetic"], out, **epochs)
    else:
        cnn.train(model, *real_train, *real_validation, cnn.LEARNING_RATES["real_only"], out, **epochs)
    images, targets = _real_arrays("test")
    probabilities = 1 / (1 + np.exp(-model.predict(images, verbose=0).astype(np.float64)))
    ids = P.real_manifest().query("split == 'test'").image_id.to_numpy()
    np.savez(out / "predictions_real_test.npz", image_ids=ids, targets=targets, probabilities=probabilities)
    return out


# ---- EfficientNet-B0 -----------------------------------------------------------------------

def efficientnet_config():
    """A copy of the recorded config with this machine's paths and no Cloud backup."""
    config = json.loads(EFFNET_CONFIG.read_text())
    work = RUNS / "efficientnet"
    config["paths"].update({
        "workspace": str(work), "protocol_dir": str(P.PROTOCOL), "runs_dir": str(work / "runs"),
        "local_cache_dir": str(work / "cache"), "real_hf_dataset": str(P.REAL_DATA),
        "synthetic_metadata_json": str(P.SYNTHETIC_DATA / "misviz_synth.json"),
        "synthetic_image_root": str(P.SYNTHETIC_DATA), "cloud_backup_prefix": "local-only"})
    config["backup"]["enabled"] = False
    work.mkdir(parents=True, exist_ok=True)
    path = work / "config.json"
    path.write_text(json.dumps(config, indent=2))
    return path


def train_efficientnet():
    """C (synthetic -> real, which also gives A) and B, then all three on the real test."""
    config = efficientnet_config()
    for experiment in ("C", "B"):
        _run([sys.executable, "-m", "effnet_aligned", "--config", config, "--experiment", experiment,
              "--run-training", "--build-cache", "--no-backup"], cwd=EFFNET_CODE)
    _run([sys.executable, "-m", "effnet_aligned.evaluate_all", "--config", config, "--run-test", "--build-cache"],
         cwd=EFFNET_CODE)
    return RUNS / "efficientnet" / "runs"


# ---- SigLIP ------------------------------------------------------------------------------------

def train_siglip():
    """B (real only) first: C reuses its real-image cache. A is C's synthetic stage."""
    runner = [sys.executable, "-m", "chart_check_experiments.siglip_runner"]
    for action in ("preflight", "prepare", "train", "test"):
        _run(runner + ["real_only", action])
    for action in ("preflight", "pipeline"):
        _run(runner + ["sequential", action])
    return RUNS / "siglip"


# ---- what a re-training produced ------------------------------------------------------------

def new_checkpoints():
    """{model key: local checkpoint} for every model re-trained under runs/ (selected by binary macro-F1)."""
    effnet = RUNS / "efficientnet" / "runs" / json.loads(EFFNET_CONFIG.read_text())["run_id"]
    candidates = {
        "cnn_A": RUNS / "cnn" / "A" / "best_binary.weights.h5",
        "cnn_B": RUNS / "cnn" / "B" / "best_binary.weights.h5",
        "cnn_C": RUNS / "cnn" / "C" / "best_binary.weights.h5",
        "efficientnet_A": effnet / "sequential" / "synthetic_adaptation" / "best_primary.weights.h5",
        "efficientnet_B": effnet / "real_only" / "real_adaptation" / "best_primary.weights.h5",
        "efficientnet_C": effnet / "sequential" / "real_adaptation" / "best_primary.weights.h5",
        "siglip_A": RUNS / "siglip" / "sequential" / "synthetic_adaptation" / "best_binary.pt",
        "siglip_B": RUNS / "siglip" / "real_only" / "finetuned_last_two" / "best_binary.pt",
        "siglip_C": RUNS / "siglip" / "sequential" / "real_adaptation" / "best_binary.pt",
    }
    return {key: path for key, path in candidates.items() if path.exists()}


def predict_test(key, weights):
    """Run a (re-trained) checkpoint on the 500 real test charts, in manifest order."""
    from .inference import load
    frame = P.real_manifest().query("split == 'test'")
    images = [image for _, image in P.real_images("test")]
    return {"image_ids": frame.image_id.to_numpy(), "targets": P.targets(frame),
            "probabilities": load(key, weights).predict(images)}
