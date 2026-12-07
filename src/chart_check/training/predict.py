"""Score charts with a finished run, from a notebook or a script.

``ChartPredictor`` rebuilds the run's model from ``runs/<run>/config.json``,
loads its kept weights (``best.pt``) and prepares every picture exactly as in
training (white background, padded to a square, then the model's own resize
and normalisation)::

    predictor = ChartPredictor.from_run("runs/efficientnet_b0_track2_real_trainval_s42")
    predictor.predict(["my_chart.png", "another.jpg"])

The answer is one row per chart: the misleading probability, the warning,
the two top-scored issues and all 12 issue probabilities. The warning uses the
threshold chosen on the run's validation charts for 10% false warnings; runs
whose validation charts also trained (``--train-on-validation``) use 0.5,
since a threshold picked on training charts would be too optimistic.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from chart_check.training.config import ExperimentConfig, GpuProfile
from chart_check.training.data.transforms import ChartTransform
from chart_check.training.labels import TARGET_NAMES
from chart_check.training.models.base import ChartClassifier
from chart_check.training.models.registry import build_model
from chart_check.training.runtime import autocast

logger = logging.getLogger(__name__)

ISSUES = TARGET_NAMES[1:]


class ChartPredictor:
    """A trained model plus the picture preparation it was trained with.

    Args:
        model: The trained classifier (weights loaded).
        config: The run's settings.
        device: ``"cuda"`` or ``"cpu"``.
        threshold: Misleading probability from which a chart gets a warning.
        precision: ``"fp32"``, ``"bf16"`` or ``"fp16"``.
    """

    def __init__(self, model: ChartClassifier, config: ExperimentConfig, device: str = "cpu",
                 threshold: float = 0.5, precision: str = "fp32") -> None:
        self.model = model.to(device).eval()
        self.config = config
        self.device = device
        self.threshold = threshold
        self.precision = precision
        # No augmentation: charts are scored as they are.
        self.transform = ChartTransform(model.preprocessor(), augment=None)

    @classmethod
    def from_run(cls, run_dir: str | Path, device: str | None = None, checkpoint: str = "best.pt") -> ChartPredictor:
        """Load a finished run.

        Args:
            run_dir: ``runs/<run_name>``.
            device: Default: the GPU when there is one.
            checkpoint: ``best.pt`` (the kept weights) or ``last.pt``.
        """
        run_dir = Path(run_dir)
        config = ExperimentConfig.from_json(run_dir / "config.json")
        gpu = GpuProfile.detect()
        device = device or gpu.device
        settings = config.resolve(on_gpu=device.startswith("cuda"))
        model = build_model(config, settings)
        saved = torch.load(run_dir / checkpoint, map_location="cpu", weights_only=True)
        model.load_checkpoint_state(saved["model_state"])
        threshold = 0.5 if config.train_on_validation else cls._validation_threshold(run_dir)
        precision = gpu.precision(config.precision) if device.startswith("cuda") else "fp32"
        logger.info("Loaded %s (%s) on %s, warning threshold %.3f", run_dir.name, checkpoint, device, threshold)
        return cls(model, config, device=device, threshold=threshold, precision=precision)

    @staticmethod
    def _validation_threshold(run_dir: Path) -> float:
        """The threshold chosen on validation charts for 10% false warnings, else 0.5."""
        path = run_dir / "metrics.json"
        if not path.exists():
            return 0.5
        metrics = json.loads(path.read_text(encoding="utf-8"))
        chosen = metrics.get("test", {}).get("at_validation_thresholds") or {}
        value = chosen.get("warning_threshold_10pct_on_validation")
        return float(value) if value is not None else 0.5

    def probabilities(self, images: Sequence[Image.Image], batch_size: int = 16) -> np.ndarray:
        """Probabilities ``(n, 13)``: misleading first, then the 12 issues."""
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                batch = torch.stack([self.transform(image) for image in images[start:start + batch_size]])
                with autocast(self.device, self.precision):
                    logits = self.model(batch.to(self.device))
                chunks.append(torch.sigmoid(logits.float()).cpu().numpy())
        return np.concatenate(chunks) if chunks else np.zeros((0, len(TARGET_NAMES)), np.float32)

    def predict(self, images: Sequence[Image.Image | str | Path], names: Sequence[str] | None = None) -> pd.DataFrame:
        """One row per chart.

        Args:
            images: PIL pictures or paths to picture files.
            names: Row labels (default: the file names, or 0, 1, ...).
        """
        pictures = [Image.open(i) if isinstance(i, (str, Path)) else i for i in images]
        if names is None:
            names = [Path(i).name if isinstance(i, (str, Path)) else str(n) for n, i in enumerate(images)]
        p = self.probabilities(pictures)
        rows = []
        for name, row in zip(names, p):
            top = np.argsort(-row[1:])[:2]
            rows.append({
                "chart": name,
                "p_misleading": round(float(row[0]), 3),
                "warning": bool(row[0] > self.threshold),
                "top_issue_1": ISSUES[top[0]],
                "top_issue_2": ISSUES[top[1]],
                **{f"p_{issue}": round(float(v), 3) for issue, v in zip(ISSUES, row[1:])},
            })
        return pd.DataFrame(rows).set_index("chart")

    def describe(self) -> dict[str, Any]:
        """What is loaded (for a notebook cell or a log line)."""
        return {"run": self.config.run_name, "model": self.config.model, "device": self.device,
                "precision": self.precision, "warning_threshold": round(self.threshold, 3)}
