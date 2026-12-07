"""The two-part loss: is the chart misleading, and which issues?"""

from __future__ import annotations

import logging

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

logger = logging.getLogger(__name__)


class MultiTaskLoss(nn.Module):
    """Binary loss on every chart + issue loss on misleading charts only.

    The team's loss: ``BCE(binary) + BCE(issues | truly misleading)``. A
    clean chart says nothing about *which* issue a misleading chart has, so
    clean charts do not push the 12 issue outputs towards 0.

    Args:
        pos_weight: Optional weight per issue for positive examples (rare
            issues count more), shape ``(12,)``.
    """

    def __init__(self, pos_weight: torch.Tensor | None = None) -> None:
        super().__init__()
        # A buffer moves with .to(device) and is saved with the module.
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute the loss.

        Args:
            logits: ``(batch, 13)``, binary first.
            targets: ``(batch, 13)`` in {0, 1}.

        Returns:
            The total loss and its two parts (as floats, for the history).
        """
        # Losses are computed in float32 even under mixed precision.
        logits, targets = logits.float(), targets.float()
        binary = F.binary_cross_entropy_with_logits(logits[:, 0], targets[:, 0])
        misleading = targets[:, 0] > 0.5
        if misleading.any():
            issues = F.binary_cross_entropy_with_logits(
                logits[misleading, 1:], targets[misleading, 1:], pos_weight=self.pos_weight,
            )
        else:
            # No misleading chart in this batch: a zero that keeps the graph.
            issues = logits[:, 1:].sum() * 0.0
        total = binary + issues
        return total, {"binary": float(binary.detach()), "issues": float(issues.detach())}

    @staticmethod
    def positive_weights(targets: np.ndarray, clip: tuple[float, float] = (1.0, 5.0)) -> torch.Tensor:
        """``sqrt(negatives / positives)`` per issue, on misleading training charts.

        Args:
            targets: Training targets ``(n, 13)``.
            clip: Bounds, so a very rare issue cannot dominate.

        Returns:
            ``(12,)`` float tensor. An issue without any positive gets 1.
        """
        rows = targets[targets[:, 0] > 0.5, 1:]
        positives = rows.sum(axis=0)
        negatives = len(rows) - positives
        weights = np.ones(rows.shape[1], dtype=np.float32)
        present = positives > 0
        if not present.all():
            logger.warning("%d issues have no positive training chart: weight 1", int((~present).sum()))
        weights[present] = np.sqrt(negatives[present] / positives[present])
        return torch.tensor(np.clip(weights, *clip), dtype=torch.float32)
