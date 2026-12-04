"""Build a chart classifier from its name."""

from __future__ import annotations

from chart_check.training.config import MODEL_PRESETS, ExperimentConfig, ResolvedSettings
from chart_check.training.models.base import ChartClassifier


def build_model(config: ExperimentConfig, settings: ResolvedSettings) -> ChartClassifier:
    """Create the network of an experiment.

    Args:
        config: Says which model and whether to load pretrained weights.
        settings: Image size, dropout, trainable blocks.

    Returns:
        A ``ChartClassifier`` (on the CPU; the trainer moves it).
    """
    if config.model == "cnn":
        from chart_check.training.models.cnn import SmallCNN

        return SmallCNN(image_size=settings.image_size, dropout=settings.dropout)
    if config.model == "efficientnet_b0":
        from chart_check.training.models.efficientnet import EfficientNetB0Classifier

        return EfficientNetB0Classifier(pretrained=config.pretrained, image_size=settings.image_size,
                                        dropout=settings.dropout)
    if config.model in ("siglip_base", "siglip_so400m"):
        from chart_check.training.models.siglip import SiglipClassifier

        preset = MODEL_PRESETS[config.model]
        return SiglipClassifier(
            hf_id=preset.hf_id,
            revision=preset.revision,
            trainable_blocks=settings.trainable_blocks,
            dropout=settings.dropout,
            pretrained=config.pretrained,
            image_size=settings.image_size,
        )
    raise ValueError(f"Unknown model {config.model!r}")
