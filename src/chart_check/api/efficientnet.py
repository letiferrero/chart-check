"""Inference for EfficientNet-B0 C: ImageNet -> 10,000 shared synthetic charts
-> 1,708 real charts (results/efficientnet_b0_shared_protocol/, run v1_seed42).

The model file (efficientnet_b0_sequential_10k_real.keras) is made by
scripts/export_efficientnet.py. It gives one row of 13 logits: first whether
the chart is misleading, then the 12 categories. As with SigLIP and the CNN,
the categories were trained only on misleading charts.
"""
from pathlib import Path

import numpy as np

from chart_check.preprocessing import ISSUE_LABELS, prepare_image

# The exported model's Keras name: load_model uses it to tell this model from
# the other .keras models.
NAME = "efficientnet_b0_sequential_10k_real"
SIZE = 224

# Temperatures fitted on the 395 real validation charts only (binary head on
# all of them, category head on the misleading ones), lowest log-loss, on
# 2026-12-08; re-fitted and measured in notebooks/Chart_Check_complete.ipynb
# (section 15.1). No decision changes.
TEMPERATURES = {"binary": 1.93, "categories": 1.72}


class EfficientNetChartModel:
    """EfficientNet-B0 C, already loaded from its .keras file."""

    def __init__(self, path, model):
        if tuple(model.input_shape) != (None, SIZE, SIZE, 3) or \
                tuple(model.output_shape) != (None, 1 + len(ISSUE_LABELS)):
            raise ValueError(
                f"{NAME} takes {model.input_shape} and gives {model.output_shape}, "
                f"not (None, {SIZE}, {SIZE}, 3) and (None, 13)."
            )
        self.version = Path(path).stem
        self.model = model

    def predict(self, image):
        """(binary score, the 12 scores) for a PIL image."""
        # The training's preprocessing (white background, padded to 224x224,
        # Lanczos). Pixels stay between 0 and 255: the model normalizes them.
        batch = np.asarray(prepare_image(image, (SIZE, SIZE)), dtype=np.float32)[np.newaxis]
        logits = np.asarray(self.model(batch, training=False))[0]
        if not np.isfinite(logits).all():
            raise ValueError("Invalid EfficientNet inference output")
        probabilities = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
        return float(probabilities[0]), [float(score) for score in probabilities[1:]]

    def scores(self, image):
        return self.predict(image)[1]

    def response(self, image):
        from chart_check.api.predictor import build_conditional_response

        binary, scores = self.predict(image)
        return build_conditional_response(binary, scores, self.version, TEMPERATURES)
