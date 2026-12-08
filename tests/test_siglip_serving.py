"""Contract and checkpoint identity checks without a model download."""
import numpy as np
import pytest
from PIL import Image

from chart_check.api.predictor import predict_response
from chart_check.api.schemas import PredictionResponse
from chart_check.api.siglip import FORMAT, MODEL_ID, REVISION, SiglipChartModel, validate_metadata
from chart_check.preprocessing import ISSUE_LABELS


@pytest.fixture(autouse=True)
def uncalibrated(monkeypatch, request):
    """These tests check gating, ranking and precision on the raw scores;
    the last tests of this file check the calibration itself."""
    if "temperature" in request.node.name:
        return
    from chart_check.api import siglip
    monkeypatch.setattr(siglip, "TEMPERATURES", None)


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
    assert result["issue_scores"][0]["score"] == 0.49999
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


def test_response_keeps_extreme_scores_without_rounding_or_clipping():
    model = object.__new__(SiglipChartModel)
    model.version = "siglip"
    model.predict = lambda image: (0.9999840259552002, [0.9999989271] + [0.0000000629] * 11)
    result = model.response(Image.new("RGB", (16, 16)))
    assert result["issue_scores"][0]["score"] == 0.9999989271
    assert result["issue_scores"][1]["score"] == 0.0000000629
    assert result["category_score_type"] == "conditional_on_misleading"


def test_multiple_categories_are_all_reported_not_just_top_one():
    model = object.__new__(SiglipChartModel)
    model.version = "siglip"
    model.predict = lambda image: (0.9, [0.1] * 10 + [0.8, 0.6])
    result = model.response(Image.new("RGB", (16, 16)))
    assert [r["category"] for r in result["warnings"]] == ["misrepresentation", "truncated axis"]
    assert [r["score"] for r in result["warnings"]] == [0.8, 0.6]


def test_positive_binary_does_not_invent_an_above_threshold_category():
    model = object.__new__(SiglipChartModel)
    model.version = "siglip"
    model.predict = lambda image: (0.9, [0.2] * 12)
    result = model.response(Image.new("RGB", (16, 16)))
    assert result["is_misleading"] is True
    assert result["warnings"] == []
    assert len(result["top_categories"]) == 2
    assert all(r["score"] < 0.5 for r in result["top_categories"])


def test_temperature_scaling_keeps_every_decision():
    from chart_check.api.predictor import build_conditional_response, temperature_scale

    temps = {"binary": 2.96, "categories": 1.66}
    for raw in [1.0, 0.99999, 0.9, 0.5000001, 0.4999999, 0.2, 1e-9, 0.0]:
        scaled = temperature_scale(raw, 2.96)
        assert 0 < scaled < 1
        assert (scaled >= 0.5) == (raw >= 0.5)
        assert abs(scaled - 0.5) <= abs(raw - 0.5) + 1e-12
    scores = [0.999999, 0.7, 0.2] + [0.01] * 9
    plain = build_conditional_response(0.9999999, scores, "m")
    scaled = build_conditional_response(0.9999999, scores, "m", temps)
    assert scaled["is_misleading"] == plain["is_misleading"]
    assert [w["category"] for w in scaled["warnings"]] == [w["category"] for w in plain["warnings"]]
    assert [c["category"] for c in scaled["top_categories"]] == [c["category"] for c in plain["top_categories"]]
    assert scaled["raw_binary_score"] == 0.9999999
    assert scaled["binary_score"] < 0.996
    assert scaled["score_calibration"] == "temperature_scaled_on_validation"
    assert "raw_binary_score" not in plain


def test_served_models_declare_validation_temperature_values():
    from chart_check.api import cnn, efficientnet, siglip

    for module in (siglip, cnn, efficientnet):
        assert module.TEMPERATURES["binary"] > 1
        assert module.TEMPERATURES["categories"] >= 1


def test_response_is_temperature_scaled(monkeypatch):
    from chart_check.api import siglip
    monkeypatch.setattr(siglip, "TEMPERATURES", {"binary": 2.96, "categories": 1.66})
    model = object.__new__(SiglipChartModel)
    model.version = "siglip"
    model.predict = lambda image: (0.9999999, [0.9999999, 0.6] + [0.4] * 10)
    result = PredictionResponse(**model.response(Image.new("RGB", (16, 16))))
    assert result.raw_binary_score == 0.9999999
    assert 0.99 < result.binary_score < 0.996
    assert result.is_misleading is True
    assert 0.999 < result.issue_scores[0].score < 0.99995
    assert [w.category for w in result.warnings] == ["3d", "discretized continuous variable"]
