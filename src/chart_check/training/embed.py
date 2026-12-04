"""Turn charts into feature vectors ("embeddings") with a frozen network.

The vector is what the classification heads see: 768 numbers for SigLIP
base, 1,280 for EfficientNet-B0, 256 for the small CNN. Charts that look
alike to the network get vectors that are close. The distribution analysis
(``chart_check.analysis.distribution``) uses them to measure how far the
synthetic charts are from the real ones.

By default the network has its pretrained weights only (what it "sees"
before any chart training). Give ``run_dir`` to use a trained run's
``best.pt`` instead (what it sees after training).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from chart_check.training.config import ExperimentConfig, GpuProfile
from chart_check.training.data.dataset import ChartDataset, build_loader
from chart_check.training.data.transforms import ChartTransform, RealismAugment
from chart_check.training.labels import TargetEncoder
from chart_check.training.models.base import ChartClassifier
from chart_check.training.models.registry import build_model
from chart_check.training.runtime import autocast

logger = logging.getLogger(__name__)


class Embedder:
    """Feature vectors of charts from one frozen network.

    Args:
        model: ``cnn``, ``efficientnet_b0``, ``siglip_base`` or ``siglip_so400m``.
        run_dir: Optional finished run whose ``best.pt`` is loaded.
        batch_size: Charts per forward pass.
        gpu: The machine (detected when ``None``).
    """

    def __init__(self, model: str = "siglip_base", run_dir: str | Path | None = None, batch_size: int = 16,
                 gpu: GpuProfile | None = None) -> None:
        self.gpu = gpu or GpuProfile.detect()
        if run_dir is not None:
            config = ExperimentConfig.from_json(Path(run_dir) / "config.json")
            if config.model != model:
                logger.info("Using the run's model %s instead of %s", config.model, model)
        else:
            config = ExperimentConfig(model=model)
        self.name = config.model if run_dir is None else f"{config.model}@{Path(run_dir).name}"
        self.network: ChartClassifier = build_model(config, config.resolve(on_gpu=self.gpu.is_gpu))
        if run_dir is not None:
            saved = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=True)
            self.network.load_checkpoint_state(saved["model_state"])
        self.network.to(self.gpu.device).eval()
        self.batch_size = batch_size
        # No augmentation: the same chart always gives the same vector.
        self.transform = ChartTransform(self.network.preprocessor(), RealismAugment())

    @property
    def dimension(self) -> int:
        """Length of one vector."""
        return int(self.network.head_binary.in_features)

    def embed(self, arrow: Any, is_synthetic: bool = False) -> np.ndarray:
        """Vectors of every chart of an Arrow dataset, shape ``(n, dimension)``.

        Args:
            arrow: A Hugging Face ``Dataset`` with an ``image`` column.
            is_synthetic: Which label column to read (labels are not used
                here, but the dataset class needs a valid column).
        """
        dataset = ChartDataset(arrow, TargetEncoder("v1"), self.transform, is_synthetic=is_synthetic, train=False)
        loader, _ = build_loader([dataset], self.batch_size, False, 0, 0, self.gpu.is_gpu)
        precision = self.gpu.precision("auto")
        parts = []
        with torch.no_grad():
            for number, (inputs, _) in enumerate(loader, start=1):
                with autocast(self.gpu.device, precision):
                    features = self.network.encode(inputs.to(self.gpu.device))
                parts.append(features.float().cpu().numpy())
                if number % 10 == 0:
                    logger.info("%s: %d / %d charts", self.name, number * self.batch_size, len(dataset))
        return np.concatenate(parts) if parts else np.zeros((0, self.dimension), dtype=np.float32)
