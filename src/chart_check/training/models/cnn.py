"""A small CNN trained from random weights: the "no transfer learning" baseline."""

from __future__ import annotations

import torch
from torch import nn

from chart_check.training.data.transforms import ResizeNormalize
from chart_check.training.models.base import ChartClassifier


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two 3x3 convolutions (each + batch norm + ReLU), then 2x2 max pooling."""
    layers: list[nn.Module] = []
    for channels_in in (in_channels, out_channels):
        layers += [
            nn.Conv2d(channels_in, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
    layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class SmallCNN(ChartClassifier):
    """Four convolution blocks (32, 64, 128, 256 filters), global average pooling.

    The same architecture as the Keras reference ``build_scratch``.

    Args:
        image_size: Input side in pixels.
        dropout: Dropout before the heads.
    """

    family = "cnn"

    def __init__(self, image_size: int = 224, dropout: float = 0.3) -> None:
        super().__init__(feature_dim=256, dropout=dropout)
        self.image_size = image_size
        self.features = nn.Sequential(
            _conv_block(3, 32), _conv_block(32, 64), _conv_block(64, 128), _conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        """Pictures ``(batch, 3, H, W)`` -> features ``(batch, 256)``."""
        return self.pool(self.features(inputs)).flatten(1)

    def preprocessor(self) -> ResizeNormalize:
        """224 x 224, ImageNet normalisation (like EfficientNet)."""
        return ResizeNormalize(self.image_size)
