"""Inference for the CNN trained from scratch on real charts only
(Drive: data-chart-check/experiments/diogo/cnn-from-scratch-real-only).

The model file (cnn_from_scratch_real_only.keras) is made from the training's
architecture and selected weights by scripts/export_cnn.py. It gives one row
of 13 logits: first whether the chart is misleading, then the 12 categories.
As with SigLIP, the categories were trained only on misleading charts.
"""
from pathlib import Path

import numpy as np

from chart_check.preprocessing import ISSUE_LABELS

# The name the training gave the model: load_model uses it to tell this CNN
# from the other .keras models.
NAME = "cnn_from_scratch_real_only"
SIZE = 224

# Temperatures fitted on the 395 real validation charts only (binary head on
# all of them, category head on the misleading ones), lowest log-loss, on
# 2026-12-08; re-fitted and measured in notebooks/Chart_Check_complete.ipynb
# (section 15.1). No decision changes.
# The CNN's category head fitted 0.97: already calibrated, left as it is.
TEMPERATURES = {"binary": 1.67, "categories": 1.0}


def prepare(image):
    """The training's preprocess_real_image_aligned (protocol/frozen_preprocessing.py):
    white background, resized to fit 224x224 (bilinear, antialiased),
    centred on white, pixels between 0 and 1."""
    import tensorflow as tf

    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    with tf.device("/CPU:0"):
        array = tf.image.convert_image_dtype(tf.convert_to_tensor(rgba), tf.float32)
        rgb, alpha = array[:, :, :3], array[:, :, 3:4]
        array = rgb * alpha + (1.0 - alpha)
        array = tf.image.resize(array, [SIZE, SIZE], method="bilinear",
                                preserve_aspect_ratio=True, antialias=True)
        height, width = tf.shape(array)[0], tf.shape(array)[1]
        pad_height, pad_width = SIZE - height, SIZE - width
        array = tf.pad(
            array,
            [[pad_height // 2, pad_height - pad_height // 2],
             [pad_width // 2, pad_width - pad_width // 2],
             [0, 0]],
            constant_values=1.0,
        )
        array = tf.clip_by_value(array, 0.0, 1.0)
        return tf.ensure_shape(array, [SIZE, SIZE, 3]).numpy()


class CnnChartModel:
    """The CNN from scratch, already loaded from its .keras file."""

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
        batch = prepare(image)[np.newaxis]
        logits = np.asarray(self.model(batch, training=False))[0]
        if not np.isfinite(logits).all():
            raise ValueError("Invalid CNN inference output")
        probabilities = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
        return float(probabilities[0]), [float(score) for score in probabilities[1:]]

    def scores(self, image):
        return self.predict(image)[1]

    def response(self, image):
        from chart_check.api.predictor import build_conditional_response

        binary, scores = self.predict(image)
        return build_conditional_response(binary, scores, self.version, TEMPERATURES)
