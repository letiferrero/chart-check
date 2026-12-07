"""Loads the trained model and turns its scores into API responses."""

from pathlib import Path

import numpy as np
from PIL import Image

from chart_check.preprocessing import ISSUE_LABELS, prepare_image

# Provisional threshold from the API contract, the same for every category.
THRESHOLD = 0.5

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
    "Experimental model. Scores are not calibrated probabilities. "
    "Design warnings do not constitute factual verification or precise "
    "issue localization, and no warnings does not mean the chart is accurate."
)


class ChartModel:
    """A trained Keras model that gives one score per issue category."""

    def __init__(self, path):
        # Imported here so the API can still run the mock without TensorFlow.
        import keras

        path = Path(path)
        self.version = path.stem
        # safe_mode refuses files that would run arbitrary code when loaded.
        self.model = keras.saving.load_model(path, compile=False, safe_mode=True)

        # A model with two heads gives "binary" (misleading at all) and
        # "issues" (the 12 categories): only "issues" is used.
        self.output = None
        if len(self.model.outputs) > 1:
            if "issues" not in self.model.output_names:
                raise ValueError(
                    f"The model has the outputs {self.model.output_names}, "
                    'but none is called "issues".'
                )
            self.output = self.model.output_names.index("issues")
        outputs = self.model.outputs[self.output or 0].shape[-1]
        if outputs != len(ISSUE_LABELS):
            raise ValueError(
                f"The model gives {outputs} scores, "
                f"but {len(ISSUE_LABELS)} categories are expected."
            )

    def scores(self, image):
        """Return the 12 scores for a PIL image, in the order of ISSUE_LABELS."""
        # Same preparation as in training. Pixels stay between 0 and 255,
        # because the model normalizes them itself.
        prepared = prepare_image(image)
        batch = np.asarray(prepared, dtype=np.float32)[np.newaxis]
        result = self.model(batch, training=False)
        if self.output is not None:
            result = result["issues"] if isinstance(result, dict) else result[self.output]
        result = np.asarray(result)[0]
        return [float(score) for score in np.clip(result, 0.0, 1.0)]


class TorchChartModel:
    """A PyTorch EfficientNet-B0 with two heads, saved as a state_dict (.pt).

    head_binary says whether the chart is misleading at all; head_issues
    gives the 12 categories in the order of ISSUE_LABELS. The API reports
    the 12 issue scores.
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
        state = torch.load(path, map_location="cpu", weights_only=True)
        # Some checkpoints keep the weights under one of these keys.
        state = state.get("model_state_dict", state.get("state_dict", state))
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    def prepare(self, image):
        """Same preparation as in training: white background, stretched to 224x224."""
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        rgb = Image.alpha_composite(background, rgba).convert("RGB")
        resized = rgb.resize(self.SIZE, Image.Resampling.BILINEAR)
        array = (np.asarray(resized, dtype=np.float32) / 255.0 - self.MEAN) / self.STD
        return array.transpose(2, 0, 1)  # channels first

    def scores(self, image):
        """Return the 12 scores for a PIL image, in the order of ISSUE_LABELS."""
        torch = self._torch
        batch = torch.from_numpy(self.prepare(image))[None]
        with torch.no_grad():
            _, issues = self.model(batch)
        return [float(score) for score in torch.sigmoid(issues)[0]]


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


def load_model(path):
    """Load a .keras (Keras) or .pt (PyTorch) model file."""
    if Path(path).suffix == ".pt":
        return TorchChartModel(path)
    return ChartModel(path)


def build_response(scores, model_version):
    """Build the /predict answer described in the API contract."""
    issue_scores = [
        {"category": category, "score": round(score, 4)}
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
