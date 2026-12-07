"""EfficientNet-B0 (torchvision, ImageNet weights) with the two heads.

The module names are the ones the API's ``TorchChartModel`` loads with
``strict=True``: ``features.*`` (the torchvision backbone), ``pool``,
``head_binary`` and ``head_issues``. A ``state_dict`` saved from this class
is served by the API as it is.
"""

from __future__ import annotations

import torch
from torch import nn

from chart_check.training.data.transforms import ResizeNormalize
from chart_check.training.models.base import ChartClassifier


class EfficientNetB0Classifier(ChartClassifier):
    """EfficientNet-B0 backbone fine-tuned end to end.

    Args:
        pretrained: Load torchvision's ImageNet weights (download on first
            use). Tests use ``False``.
        image_size: Input side in pixels.
        dropout: Dropout before the heads.
    """

    family = "efficientnet_b0"

    def __init__(self, pretrained: bool = True, image_size: int = 224, dropout: float = 0.2) -> None:
        super().__init__(feature_dim=1280, dropout=dropout)
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        # Keep only the convolutional part; torchvision's classifier is
        # replaced by our two heads.
        self.features = efficientnet_b0(weights=weights).features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.image_size = image_size

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        """Pictures ``(batch, 3, H, W)`` -> features ``(batch, 1280)``."""
        return self.pool(self.features(inputs)).flatten(1)

    def preprocessor(self) -> ResizeNormalize:
        """224 x 224 bilinear, ImageNet mean/std: the API's preprocessing."""
        return ResizeNormalize(self.image_size)
