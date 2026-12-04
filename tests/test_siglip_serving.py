"""Contract and checkpoint identity checks without a model download."""
import numpy as np
import pytest
from PIL import Image

from chart_check.api.predictor import predict_response
from chart_check.api.schemas import PredictionResponse
from chart_check.api.siglip import FORMAT, MODEL_ID, REVISION, SiglipChartModel, validate_metadata
from chart_check.preprocessing import ISSUE_LABELS


def metadata():
    return dict(format=FORMAT, model_id=MODEL_ID, revision=REVISION,
                category_order=list(ISSUE_LABELS), stage="real_adaptation",
                selection="binary_macro_f1", threshold=0.5,
                prefix_storage_dtype="float16")


@pytest.mark.parametrize("key,value", [
    ("revision", "main"), ("selection", "category_macro_f1"),
    ("category_order", list(reversed(ISSUE_LABELS))),
    ("prefix_storage_dtype", "float32"), ("threshold", 0.4),
])
def test_refuse_incompatible_artifact(key, value):
    payload = metadata()
    payload[key] = value
    with pytest.raises(ValueError, match=key):
        validate_metadata(payload)


@pytest.mark.parametrize("binary,positive", [(0.49, False), (0.5, True)])
def test_binary_gate_and_rankings(binary, positive):
    model = object.__new__(SiglipChartModel)
    model.version = "siglip_sequential_10k_real_binary"
    # High category scores must not override a negative binary decision.
    model.predict = lambda image: (binary, np.linspace(0.1, 0.99, 12).tolist())
    result = predict_response(model, Image.new("RGB", (16, 16)))
    checked = PredictionResponse(**result)
    assert checked.is_misleading is positive
    assert checked.binary_score == binary
    assert len(checked.issue_scores) == 12
    if positive:
        assert len(checked.top_categories) == 2
        assert checked.top_categories[0].category == ISSUE_LABELS[-1]
        assert checked.warnings
    else:
        assert checked.warnings == []
        assert checked.top_categories == []


def test_threshold_uses_unrounded_category_score():
    model = object.__new__(SiglipChartModel)
    model.version = "siglip"
    model.predict = lambda image: (0.8, [0.49999] + [0.1] * 11)
    result = model.response(Image.new("RGB", (16, 16)))
    assert result["issue_scores"][0]["score"] == 0.5
    assert result["warnings"] == []


def test_http_keeps_both_siglip_outputs(monkeypatch):
    from io import BytesIO
    from fastapi.testclient import TestClient
    from chart_check.api import main

    model = object.__new__(SiglipChartModel)
    model.version = "siglip"
    model.predict = lambda image: (0.8, [0.7] + [0.1] * 11)
    monkeypatch.setattr(main, "get_model", lambda: model)
    buffer = BytesIO()
    Image.new("RGB", (16, 16)).save(buffer, format="PNG")
    response = TestClient(main.app).post(
        "/predict", files={"file": ("chart.png", buffer.getvalue(), "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["binary_score"] == 0.8
    assert body["is_misleading"] is True
    assert len(body["top_categories"]) == 2
    assert len(body["issue_scores"]) == 12
