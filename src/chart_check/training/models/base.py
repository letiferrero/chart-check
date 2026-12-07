"""The shape every chart classifier shares.

A backbone turns a picture into one feature vector; two linear heads read
it:

- ``head_binary`` (1 output): is the chart misleading?
- ``head_issues`` (12 outputs): which issues, in ``ISSUE_LABELS`` order.

``forward`` returns the 13 logits side by side (column 0 = binary), the
layout of the targets, the losses, the metrics and the prediction files.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any

import torch
from torch import nn

from chart_check.preprocessing import ISSUE_LABELS


class ChartClassifier(nn.Module, ABC):
    """Base class: a backbone (``encode``) and the two heads.

    Args:
        feature_dim: Size of the backbone's feature vector.
        dropout: Dropout applied to the features before the heads.
    """

    #: Name used in configs and exports (set by subclasses).
    family = "base"

    def __init__(self, feature_dim: int, dropout: float) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.dropout = nn.Dropout(dropout)
        self.head_binary = nn.Linear(feature_dim, 1)
        self.head_issues = nn.Linear(feature_dim, len(ISSUE_LABELS))

    @abstractmethod
    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        """Backbone: model inputs -> features of shape ``(batch, feature_dim)``."""

    @abstractmethod
    def preprocessor(self) -> Any:
        """The picture -> tensor step this backbone expects."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Inputs -> logits ``(batch, 13)``: binary first, then the 12 issues."""
        features = self.dropout(self.encode(inputs))
        return torch.cat([self.head_binary(features), self.head_issues(features)], dim=1)

    # Parameters -------------------------------------------------------------

    def head_parameters(self) -> Iterator[nn.Parameter]:
        """The heads' weights."""
        yield from self.head_binary.parameters()
        yield from self.head_issues.parameters()

    def encoder_parameters(self) -> Iterator[nn.Parameter]:
        """Trainable backbone weights (frozen ones are skipped)."""
        heads = {id(p) for p in self.head_parameters()}
        for parameter in self.parameters():
            if id(parameter) not in heads and parameter.requires_grad:
                yield parameter

    def param_groups(self, encoder_lr: float, head_lr: float, freeze_encoder: bool = False) -> list[dict[str, Any]]:
        """AdamW parameter groups: one learning rate for the backbone, one for the heads.

        Args:
            encoder_lr: Backbone learning rate.
            head_lr: Head learning rate.
            freeze_encoder: Leave the backbone out (heads-only warm-up).
        """
        groups = [{"params": list(self.head_parameters()), "lr": head_lr, "name": "heads"}]
        if not freeze_encoder:
            encoder = list(self.encoder_parameters())
            if encoder:
                groups.insert(0, {"params": encoder, "lr": encoder_lr, "name": "encoder"})
        return groups

    def set_encoder_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze the trainable part of the backbone.

        Subclasses with a permanently frozen part (SigLIP's first blocks)
        override ``trainable_modules`` so those stay frozen.
        """
        for module in self.trainable_modules():
            module.requires_grad_(trainable)

    def trainable_modules(self) -> list[nn.Module]:
        """Backbone modules that may be trained (default: all but the heads)."""
        skip = {"head_binary", "head_issues", "dropout"}
        return [module for name, module in self.named_children() if name not in skip]

    def trainable_summary(self) -> dict[str, int]:
        """Parameter counts, for the logs."""
        def count(params: Any) -> int:
            return sum(p.numel() for p in params)

        return {
            "total": count(self.parameters()),
            "trainable": count(p for p in self.parameters() if p.requires_grad),
            "encoder_trainable": count(self.encoder_parameters()),
            "heads": count(self.head_parameters()),
        }

    # Checkpoints ------------------------------------------------------------

    def checkpoint_state(self) -> dict[str, torch.Tensor]:
        """The weights a checkpoint must keep (default: all of them)."""
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}

    def load_checkpoint_state(self, state: dict[str, torch.Tensor]) -> None:
        """Load weights saved by ``checkpoint_state`` (strict)."""
        self.load_state_dict(state, strict=True)
