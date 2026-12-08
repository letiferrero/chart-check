"""Loads the trained model and turns its scores into API responses."""

from pathlib import Path

import numpy as np
from PIL import Image

from chart_check.preprocessing import (
    ISSUE_LABELS,
    SQUARE_PADDING,
    pad_to_square,
    prepare_image,
)

# Provisional threshold from the API contract, the same for every category.
THRESHOLD = 0.5

# EfficientNet-B0 files written by chart_check.training: the weights plus
# how the training charts were prepared (padded to white squares).
EFFICIENTNET_FORMAT = "chart-check-efficientnet-dual-v2"

# Texts from section 7 of docs/api_contract.md.
EXPLANATIONS = {
    "3d": "3D perspective may distort visual proportions.",
    "discretized continuous variable": (
        "Grouping continuous values may hide meaningful differences."
    ),
    "dual axis": "Different axis scales may suggest misleading relationships.",
    "inappropriate axis range": (
        "The selected axis range may distort the interpretation of values."
    ),
    "inappropriate item order": (
        "The ordering of items may influence interpretation."
    ),
    "inappropriate use of line chart": (
        "A line chart may imply an unsupported continuous relationship."
    ),
    "inappropriate use of pie chart": (
        "A pie chart may be unsuitable for the represented data."
    ),
    "inconsistent binning size": "Unequal bin widths may distort comparisons.",
    "inconsistent tick intervals": (
        "Irregular tick intervals may distort perceived differences."
    ),
    "inverted axis": "A reversed axis may lead to misleading interpretations.",
    "misrepresentation": (
        "Visual elements may not accurately represent the displayed values."
    ),
    "truncated axis": (
        "A truncated axis may exaggerate differences between values."
    ),
}

DISCLAIMER = (
    "Experimental model. Scores are estimates, not certainties. "
    "Design warnings do not constitute factual verification or precise "
    "issue localization, and no warnings does not mean the chart is accurate."
)


class ChartModel:
    """A trained Keras model that gives one score per issue category."""

    def __init__(self, path, model=None):
        """model: the Keras model already loaded from path, if it was."""
        path = Path(path)
        self.version = path.stem
        self.model = model if model is not None else load_keras(path)

        # A model with two heads gives "binary" (misleading at all) and
        # "issues" (the 12 categories). Both are reported, separately.
        self.output = None
        self.binary_output = None
        if len(self.model.outputs) > 1:
            if "issues" not in self.model.output_names:
                raise ValueError(
                    f"The model has the outputs {self.model.output_names}, "
                    'but none is called "issues".'
                )
            self.output = self.model.output_names.index("issues")
            if "binary" in self.model.output_names:
                self.binary_output = self.model.output_names.index("binary")
        outputs = self.model.outputs[self.output or 0].shape[-1]
        if outputs != len(ISSUE_LABELS):
            raise ValueError(
                f"The model gives {outputs} scores, "
                f"but {len(ISSUE_LABELS)} categories are expected."
            )

    def predict(self, image):
        """(binary score or None, the 12 scores) for a PIL image.

        The binary score is None when the model has no "binary" head.
        """
        # Same preparation as in training. Pixels stay between 0 and 255,
        # because the model normalizes them itself.
        prepared = prepare_image(image)
        batch = np.asarray(prepared, dtype=np.float32)[np.newaxis]
        result = self.model(batch, training=False)

        def head(name, index):
            return result[name] if isinstance(result, dict) else result[index]

        binary = None
        if self.binary_output is not None:
            binary = float(np.clip(np.asarray(head("binary", self.binary_output))[0][0], 0.0, 1.0))
        issues = head("issues", self.output) if self.output is not None else result
        issues = np.asarray(issues)[0]
        return binary, [float(score) for score in np.clip(issues, 0.0, 1.0)]

    def scores(self, image):
        """Return the 12 scores for a PIL image, in the order of ISSUE_LABELS."""
        return self.predict(image)[1]

    def response(self, image):
        binary, scores = self.predict(image)
        if binary is None:
            return build_response(scores, self.version)
        return build_dual_response(binary, scores, self.version)


def check_efficientnet_metadata(payload, size):
    """Refuse a training-package file this class cannot serve as it was trained."""
    expected = {
        "format": EFFICIENTNET_FORMAT,
        "preprocessing": SQUARE_PADDING,
        "image_size": size,
        "category_order": list(ISSUE_LABELS),
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(
                f"Unsupported PyTorch model file: {key} is {payload.get(key)!r}, "
                f"expected {value!r}"
            )


class TorchChartModel:
    """A PyTorch EfficientNet-B0 with two heads (.pt).

    head_binary says whether the chart is misleading at all; head_issues
    gives the 12 categories in the order of ISSUE_LABELS. The API reports
    both, separately.

    Two kinds of file:
    - a bare state_dict (the historical models): uploads are stretched to
      224x224, as those models were trained;
    - a chart-check-efficientnet-dual-v2 file (chart_check.training export):
      it records that its training charts were padded to white squares,
      so uploads are padded the same way before the resize.
    """

    SIZE = (224, 224)
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # ImageNet
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, path):
        # Imported here so the API runs without PyTorch when no .pt is used.
        import torch
        from torch import nn
        from torchvision.models import efficientnet_b0

        class DualHead(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = efficientnet_b0(weights=None).features
                self.pool = nn.AdaptiveAvgPool2d(1)
                self.head_binary = nn.Linear(1280, 1)
                self.head_issues = nn.Linear(1280, len(ISSUE_LABELS))

            def forward(self, x):
                x = self.pool(self.features(x)).flatten(1)
                return self.head_binary(x), self.head_issues(x)

        path = Path(path)
        self.version = path.stem
        self._torch = torch
        self.model = DualHead()
        # weights_only refuses files that would run arbitrary code when loaded.
        # strict fails if the file does not have exactly this architecture.
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if "format" in saved:
            # A training-package file: it says how its charts were prepared.
            check_efficientnet_metadata(saved, self.SIZE[0])
            state = saved["weights"]
            self.pad_to_square = True
        else:
            # Some checkpoints keep the weights under one of these keys.
            state = saved.get("model_state_dict", saved.get("state_dict", saved))
            self.pad_to_square = False
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    def prepare(self, image):
        """Same preparation as in training: white background, then 224x224.

        Padded to a white square first when the file says its training
        charts were (chart_check.training exports); stretched otherwise.
        """
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        rgb = Image.alpha_composite(background, rgba).convert("RGB")
        if self.pad_to_square:
            rgb = pad_to_square(rgb)
        resized = rgb.resize(self.SIZE, Image.Resampling.BILINEAR)
        array = (np.asarray(resized, dtype=np.float32) / 255.0 - self.MEAN) / self.STD
        return array.transpose(2, 0, 1)  # channels first

    def predict(self, image):
        """(binary score, the 12 scores) for a PIL image."""
        torch = self._torch
        batch = torch.from_numpy(self.prepare(image))[None]
        with torch.no_grad():
            binary, issues = self.model(batch)
        binary_score = float(torch.sigmoid(binary)[0][0])
        return binary_score, [float(score) for score in torch.sigmoid(issues)[0]]

    def scores(self, image):
        """Return the 12 scores for a PIL image, in the order of ISSUE_LABELS."""
        return self.predict(image)[1]

    def response(self, image):
        binary, scores = self.predict(image)
        return build_dual_response(binary, scores, self.version)


class ChartDetector:
    """A Keras model that says whether an image is a chart at all.

    It gives one score, from 0 (not a chart) to 1 (a chart), e.g.
    chart_detector/efficientnet_b0_chart_detector_bin in the bucket.
    """

    def __init__(self, path):
        import keras

        path = Path(path)
        self.version = path.stem
        self.model = keras.saving.load_model(path, compile=False, safe_mode=True)
        shapes = [output.shape[-1] for output in self.model.outputs]
        if shapes != [1]:
            raise ValueError(
                f"A chart detector gives one score, but this model gives {shapes}."
            )

    def score(self, image):
        """How strongly the model sees a chart in a PIL image, from 0 to 1."""
        # Same preparation as the issue models: the model normalizes the
        # pixels itself.
        batch = np.asarray(prepare_image(image), dtype=np.float32)[np.newaxis]
        result = np.asarray(self.model(batch, training=False)).reshape(-1)[0]
        return float(np.clip(result, 0.0, 1.0))


def load_detector(path):
    """Load a chart detector from a .keras file."""
    return ChartDetector(path)


MODEL_SUFFIXES = (".keras", ".pt")


def load_keras(path):
    # Imported here so the API can still run the mock without TensorFlow.
    import keras

    # safe_mode refuses files that would run arbitrary code when loaded.
    return keras.saving.load_model(path, compile=False, safe_mode=True)


def load_model(path):
    """Load a .keras (Keras) or .pt (PyTorch) model file."""
    if Path(path).suffix == ".keras":
        model = load_keras(path)
        from chart_check.api import cnn, efficientnet
        if model.name == cnn.NAME:
            return cnn.CnnChartModel(path, model)
        if model.name == efficientnet.NAME:
            return efficientnet.EfficientNetChartModel(path, model)
        return ChartModel(path, model)
    if Path(path).suffix == ".pt":
        import torch
        state = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "format" in state:
            from chart_check.api.siglip import FORMAT, SiglipChartModel
            if state["format"] != FORMAT:
                raise ValueError("Unsupported model artifact format")
            return SiglipChartModel(path, payload=state)
        del state
        return TorchChartModel(path)
    return ChartModel(path)


def build_response(scores, model_version):
    """Build the /predict answer described in the API contract."""
    issue_scores = [
        {"category": category, "score": float(score)}
        for category, score in zip(ISSUE_LABELS, scores, strict=True)
    ]

    warnings = [
        {**item, "explanation": EXPLANATIONS[item["category"]]}
        for item in issue_scores
        if item["score"] >= THRESHOLD
    ]
    warnings.sort(key=lambda item: item["score"], reverse=True)

    return {
        "model_version": model_version,
        "is_mock": False,
        "issue_scores": issue_scores,
        "warnings": warnings,
        "disclaimer": DISCLAIMER,
    }


def build_dual_response(binary_score, scores, model_version):
    """The /predict answer of an EfficientNet with a binary and an issues head.

    The two heads were trained as independent outputs, so they are reported
    side by side and may disagree: the category scores and warnings are the
    issues head's own, never zeroed or rescaled to match the binary decision.
    (SigLIP's categories are conditional on a misleading chart instead; see
    siglip.py.)
    """
    result = build_response(scores, model_version)
    result.update(binary_score=float(binary_score), is_misleading=binary_score >= THRESHOLD)
    return result


def temperature_scale(score, temperature):
    """sigmoid(logit(score) / temperature), in float64.

    A temperature above 1 moves scores away from 0 and 1 without moving any
    across 0.5, so every decision at the 0.5 threshold stays the same.
    """
    score = min(max(float(score), 1e-15), 1 - 1e-15)
    logit = np.log(score) - np.log1p(-score)
    return float(1.0 / (1.0 + np.exp(-logit / temperature)))


def build_conditional_response(binary_score, scores, model_version, temperatures=None):
    """The /predict answer of a model whose categories were trained only on
    misleading charts (SigLIP, the CNN from scratch, EfficientNet C): the
    category scores answer "if it is misleading, how?", so they warn only when
    the binary decision is positive.

    temperatures: {"binary": T, "categories": T}, fitted on the real
    validation set only (notebooks/Chart_Check_complete.ipynb, section 15.1). Scores are then
    reported temperature-scaled, so the model is less overconfident; the raw
    binary score is kept in raw_binary_score. Decisions do not change.
    """
    raw_binary = float(binary_score)
    if temperatures:
        binary_score = temperature_scale(binary_score, temperatures["binary"])
        scores = [temperature_scale(score, temperatures["categories"]) for score in scores]
    result = build_response(scores, model_version)
    positive = binary_score >= THRESHOLD
    result.update(binary_score=binary_score, is_misleading=positive,
                  category_score_type="conditional_on_misleading")
    if temperatures:
        result.update(raw_binary_score=raw_binary,
                      score_calibration="temperature_scaled_on_validation")
    ranked = sorted(range(len(ISSUE_LABELS)), key=lambda index: scores[index], reverse=True)
    result["top_categories"] = (
        [result["issue_scores"][index] for index in ranked[:2]] if positive else []
    )
    # Apply the threshold before display rounding, as in evaluation.
    result["warnings"] = [
        {**result["issue_scores"][index],
         "explanation": EXPLANATIONS[ISSUE_LABELS[index]]}
        for index in ranked if positive and scores[index] >= THRESHOLD
    ]
    return result


def predict_response(model, image):
    """Keep legacy responses; dual-output models provide their binary decision."""
    if hasattr(model, "response"):
        return model.response(image)
    return build_response(model.scores(image), model.version)
