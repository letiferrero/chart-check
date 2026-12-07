"""EfficientNet-B0 C: loading, preprocessing and the /predict answer."""
import numpy as np
import pytest
from PIL import Image

from chart_check.api.efficientnet import NAME, EfficientNetChartModel
from chart_check.api.model_store import supported_models
from chart_check.api.predictor import load_model
from chart_check.api.schemas import PredictionResponse
from scripts.export_efficientnet import export


def small_model(name=NAME, outputs=13):
    """A tiny model with EfficientNet C's input, output and name. Its logits
    are the mean pixel times fixed weights, so a test can see the pixels."""
    import keras

    inputs = keras.Input((224, 224, 3), name="image")
    x = keras.layers.GlobalAveragePooling2D(name="avg_pool")(inputs)
    dense = keras.layers.Dense(outputs, name="logits")
    model = keras.Model(inputs, dense(x), name=name)
    weights = np.zeros((3, outputs), dtype="float32")
    weights[:, 0] = 1 / 255  # binary logit = mean pixel / 85 for a grey image
    dense.set_weights([weights, np.zeros(outputs, dtype="float32")])
    return model


def test_loaded_by_name(tmp_path):
    path = tmp_path / f"{NAME}.keras"
    small_model().save(path)
    model = load_model(path)
    assert isinstance(model, EfficientNetChartModel) and model.version == NAME


def test_other_name_is_not_efficientnet(tmp_path):
    path = tmp_path / "something.keras"
    small_model(name="something_else", outputs=12).save(path)
    assert not isinstance(load_model(path), EfficientNetChartModel)


def test_wrong_outputs_refused(tmp_path):
    path = tmp_path / f"{NAME}.keras"
    small_model(outputs=12).save(path)
    with pytest.raises(ValueError, match="13"):
        load_model(path)


def test_pixels_reach_the_model_between_0_and_255():
    model = EfficientNetChartModel(f"{NAME}.keras", small_model())
    binary, scores = model.predict(Image.new("RGB", (300, 120), "white"))
    # Mean pixel 255 on every channel: logit 3, sigmoid(3) = 0.9526.
    assert binary == pytest.approx(1 / (1 + np.exp(-3.0)), rel=1e-5)
    assert scores == pytest.approx([0.5] * 12)


def test_response_is_conditional_on_misleading():
    model = EfficientNetChartModel(f"{NAME}.keras", small_model())
    response = model.response(Image.new("RGBA", (50, 80), (0, 0, 0, 0)))
    PredictionResponse(**response)
    assert response["category_score_type"] == "conditional_on_misleading"
    assert response["model_version"] == NAME
    assert response["is_misleading"] is True  # transparent -> white -> logit 3
    assert len(response["top_categories"]) == 2


def test_offered_by_default(monkeypatch):
    monkeypatch.delenv("SUPPORTED_MODELS", raising=False)
    assert NAME in supported_models()


def test_export_refuses_other_checkpoints(tmp_path):
    other = tmp_path / "other.weights.h5"
    other.write_bytes(b"not the selected checkpoint")
    with pytest.raises(ValueError, match="SHA-256"):
        export(other, tmp_path / "x.keras")
