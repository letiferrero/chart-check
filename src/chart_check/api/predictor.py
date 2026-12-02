"""Loads the trained model and turns its scores into API responses."""

from pathlib import Path

import numpy as np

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

        outputs = self.model.output_shape[-1]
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
        result = np.asarray(self.model(batch, training=False))[0]
        return [float(score) for score in np.clip(result, 0.0, 1.0)]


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
