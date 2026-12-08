"""The nine models (3 families x 3 training regimes) and where their files are.

Every file lives in the public bucket gs://charts_models (readable without a
Google account), and is downloaded once into the local cache. Checkpoints are
verified against the SHA-256 recorded when they were trained.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

BUCKET_URL = "https://storage.googleapis.com/charts_models/"
REPO = Path(__file__).resolve().parents[3]   # src/chart_check/experiments -> repository
CACHE = Path(os.environ.get("CHART_CHECK_CACHE", Path.home() / ".cache" / "chart_check_experiments"))

FAMILIES = ("cnn", "efficientnet", "siglip")
FAMILY_NAMES = {"cnn": "CNN from scratch", "efficientnet": "EfficientNet-B0", "siglip": "SigLIP"}
REGIMES = ("A", "B", "C")
REGIME_NAMES = {"A": "A · synthetic only", "B": "B · real only", "C": "C · synthetic → real"}


@dataclass(frozen=True)
class Phase:
    """One training phase and its history file (columns renamed by history.py)."""
    name: str
    history: str          # bucket path
    validation: str       # "synthetic" or "real"
    selected_epoch: int | None = None   # 1-based epoch picked in this phase, if any


@dataclass(frozen=True)
class Model:
    family: str
    regime: str
    test_predictions: str            # bucket path to an .npz (image_ids, targets, probabilities)
    checkpoint: str                  # bucket path of the selected checkpoint
    checkpoint_sha256: str
    selected_epoch: int
    phases: tuple[Phase, ...]
    validation_predictions: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def key(self):
        return f"{self.family}_{self.regime}"

    @property
    def label(self):
        return f"{FAMILY_NAMES[self.family]} {self.regime}"


_CNN = "cnn_from_scratch/shared_protocol/"
_EFF = "efficientnet_b0/shared_protocol/v1_seed42/"
_SIG = "siglip/shared_protocol/"

MODELS = {m.key: m for m in [
    # ---- CNN from scratch (Diogo Borges) -------------------------------------------------
    Model("cnn", "A",
          test_predictions=_CNN + "A_synthetic_only/results/held_out_test/official_test_predictions.npz",
          checkpoint=_CNN + "A_synthetic_only/checkpoints/best_binary.weights.h5",
          checkpoint_sha256="b6b5802fa17ae0b1ab855973d9f0c3868032da75ec700c96dd66813bc1aae7f1",
          selected_epoch=46,
          phases=(Phase("syn.", _CNN + "A_synthetic_only/historical_training/training_history.csv", "synthetic", 46),),
          extra=dict(architecture=_CNN + "A_synthetic_only/checkpoints/architecture.json")),
    Model("cnn", "B",
          test_predictions=_CNN + "B_real_only/held_out_test/official_test_predictions.npz",
          validation_predictions=_CNN + "B_real_only/validation/official_validation_predictions.npz",
          checkpoint="cnn_from_scratch/cnn_from_scratch_real_only/cnn_from_scratch_real_only.keras",
          checkpoint_sha256="b7933597349a6b63b130fdf53d65f6f026f021128d1f24e35ce108b62f71ef2a",
          selected_epoch=27,
          phases=(Phase("real", _CNN + "B_real_only/training_history.csv", "real", 27),)),
    Model("cnn", "C",
          test_predictions=_CNN + "C_sequential_synthetic_to_real/results/held_out_test/official_test_predictions.npz",
          checkpoint=_CNN + "C_sequential_synthetic_to_real/checkpoints/best_binary.weights.h5",
          checkpoint_sha256="84d843fcd3d029763267ab9588144b69baa9ba5800ead6af250751e338c16e84",
          selected_epoch=31,
          phases=(Phase("syn.", _CNN + "A_synthetic_only/historical_training/training_history.csv", "synthetic", 46),
                  Phase("real", _CNN + "C_sequential_synthetic_to_real/results/training_history.csv", "real", 31)),
          extra=dict(architecture=_CNN + "C_sequential_synthetic_to_real/checkpoints/architecture.json")),
    # ---- EfficientNet-B0 (José Maria Larrosa / Jacopo Panza, run v1_seed42) ---------------
    # A is C's synthetic-stage checkpoint: one sequential run gives both.
    Model("efficientnet", "A",
          test_predictions=_EFF + "synthetic_only/evaluation/predictions_real_test.npz",
          validation_predictions=_EFF + "synthetic_only/evaluation/predictions_real_validation.npz",
          checkpoint=_EFF + "sequential/synthetic_adaptation/best_primary.weights.h5",
          checkpoint_sha256="3cdcfbbe4cb6f7f038326363aa2dc1b2965b9992d130b467852626d238c4a197",
          selected_epoch=6,
          phases=(Phase("syn. warm-up", _EFF + "sequential/synthetic_head_warmup/history.csv", "synthetic", 17),
                  Phase("syn. fine-tune", _EFF + "sequential/synthetic_adaptation/history.csv", "synthetic", 6))),
    Model("efficientnet", "B",
          test_predictions=_EFF + "real_only/evaluation/predictions_real_test.npz",
          validation_predictions=_EFF + "real_only/evaluation/predictions_real_validation.npz",
          checkpoint=_EFF + "real_only/real_adaptation/best_primary.weights.h5",
          checkpoint_sha256="b2c365d2413a87c71e226f8021410887695422c3d478a2a413607b71580dc503",
          selected_epoch=46,
          phases=(Phase("real warm-up", _EFF + "real_only/head_warmup/history.csv", "real", 46),
                  Phase("real fine-tune", _EFF + "real_only/real_adaptation/history.csv", "real", None))),
    Model("efficientnet", "C",
          test_predictions=_EFF + "sequential/evaluation/predictions_real_test.npz",
          validation_predictions=_EFF + "sequential/evaluation/predictions_real_validation.npz",
          checkpoint=_EFF + "sequential/real_adaptation/best_primary.weights.h5",
          checkpoint_sha256="e9a103050d85f516b232259ff5a87d2a599c7d58cd09d95ab294933d2b959ec0",
          selected_epoch=27,
          phases=(Phase("syn. warm-up", _EFF + "sequential/synthetic_head_warmup/history.csv", "synthetic", 17),
                  Phase("syn. fine-tune", _EFF + "sequential/synthetic_adaptation/history.csv", "synthetic", 6),
                  Phase("real fine-tune", _EFF + "sequential/real_adaptation/history.csv", "real", 27))),
    # ---- SigLIP Base (Letizia Ferrero) -----------------------------------------------------
    Model("siglip", "A",
          test_predictions=_SIG + "A_synthetic_only/predictions/real_test.npz",
          validation_predictions=_SIG + "A_synthetic_only/predictions/real_validation.npz",
          checkpoint=_SIG + "A_synthetic_only/primary.pt",
          checkpoint_sha256="51202afbf48f8dc792cae5d78c9ce39c81f66e95e58cd975bf80a593b08a7e4c",
          selected_epoch=5,
          phases=(Phase("syn. warm-up", _SIG + "A_synthetic_only/histories/synthetic_head_warmup.csv", "synthetic", 6),
                  Phase("syn. fine-tune", _SIG + "A_synthetic_only/histories/synthetic_adaptation.csv", "synthetic", 5)),
          extra=dict(handoff=_SIG + "A_synthetic_only/handoff.json")),
    Model("siglip", "B",
          test_predictions=_SIG + "B_real_only/predictions/real_test.npz",
          validation_predictions=_SIG + "B_real_only/predictions/real_validation.npz",
          checkpoint=_SIG + "B_real_only/primary.pt",
          checkpoint_sha256="fbbd9e4eaa800b4d0d75ed1ed26e85820cac33623655b531a10a06fbd37c1430",
          selected_epoch=6,
          phases=(Phase("real warm-up", _SIG + "B_real_only/histories/head_warmup.csv", "real", 22),
                  Phase("real fine-tune", _SIG + "B_real_only/histories/finetuned_last_two.csv", "real", 6)),
          extra=dict(handoff=_SIG + "B_real_only/handoff.json")),
    Model("siglip", "C",
          test_predictions=_SIG + "C_sequential_synthetic_to_real/predictions/real_test.npz",
          validation_predictions=_SIG + "C_sequential_synthetic_to_real/predictions/real_validation.npz",
          checkpoint=_SIG + "C_sequential_synthetic_to_real/primary.pt",
          checkpoint_sha256="c36f896ce255a762dc563f835f213c48c4fb821d4a39942a6861d63512277b70",
          selected_epoch=17,
          phases=(Phase("syn. warm-up", _SIG + "C_sequential_synthetic_to_real/histories/synthetic_head_warmup.csv", "synthetic", 6),
                  Phase("syn. fine-tune", _SIG + "C_sequential_synthetic_to_real/histories/synthetic_adaptation.csv", "synthetic", 5),
                  Phase("real fine-tune", _SIG + "C_sequential_synthetic_to_real/histories/real_adaptation.csv", "real", 17)),
          extra=dict(handoff=_SIG + "C_sequential_synthetic_to_real/handoff.json")),
]}

# What the website serves (see docs/models_bucket.md).
SERVED = {"siglip": "siglip_C", "efficientnet": "efficientnet_C", "cnn": "cnn_B"}


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(path: str, expected_sha256: str | None = None) -> Path:
    """Local copy of a bucket file, downloaded on first use (no Google login needed)."""
    target = CACHE / path
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        with urllib.request.urlopen(BUCKET_URL + urllib.request.quote(path)) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
        partial.replace(target)
    if expected_sha256 is not None:
        actual = sha256_file(target)
        if actual != expected_sha256:
            raise ValueError(f"{path}: SHA-256 {actual} is not the recorded {expected_sha256}")
    return target
