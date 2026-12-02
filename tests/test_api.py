from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from chart_check.api import main
from chart_check.api.main import app, get_model
from chart_check.api.predictor import THRESHOLD, build_response
from chart_check.api.schemas import PredictionResponse
from chart_check.preprocessing import ISSUE_LABELS


client = TestClient(app)

REAL_MODEL = Path(__file__).parents[1] / "models" / "model_multilabel_test.keras"


@pytest.fixture(autouse=True)
def use_mock(monkeypatch):
    """Run every test with the mock, unless the test sets a model itself."""
    monkeypatch.setenv("MODEL_PATH", "")  # empty: mock, even if models/ has a file
    get_model.cache_clear()
    yield
    # The original function: a test may have replaced main.get_model.
    get_model.cache_clear()


class FakeModel:
    version = "fake-v1"

    def __init__(self, scores):
        self._scores = scores

    def scores(self, image):
        return self._scores


def create_image(image_format="PNG"):
    buffer = BytesIO()
    Image.new("RGB", (224, 224), "white").save(
        buffer, format=image_format
    )
    return buffer.getvalue()


def test_root():
    response = client.get("/")
    assert response.status_code == 200


def test_health():
    response = client.get("/health")
    assert response.status_code == 200


def test_predict_valid_png():
    response = client.post(
        "/predict",
        files={"file": ("chart.png", create_image(), "image/png")},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["is_mock"] is True
    assert "model_version" in data
    assert len(data["issue_scores"]) == 12
    assert "warnings" in data
    assert "disclaimer" in data

    for issue in data["issue_scores"]:
        assert 0 <= issue["score"] <= 1


def test_predict_valid_jpeg():
    response = client.post(
        "/predict",
        files={
            "file": (
                "chart.jpg",
                create_image("JPEG"),
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 200


def test_predict_invalid_format():
    response = client.post(
        "/predict",
        files={"file": ("test.txt", b"Invalid file", "text/plain")},
    )

    assert response.status_code == 415


def test_predict_corrupted_image():
    response = client.post(
        "/predict",
        files={"file": ("chart.png", b"Invalid image", "image/png")},
    )

    assert response.status_code == 400


def test_predict_oversized_file():
    response = client.post(
        "/predict",
        files={
            "file": (
                "large.png",
                b"x" * 10_000_001,
                "image/png",
            )
        },
    )

    assert response.status_code == 413


def test_predict_missing_file():
    response = client.post("/predict")

    assert response.status_code == 422


def test_build_response_follows_contract():
    scores = [0.1] * 12
    scores[ISSUE_LABELS.index("truncated axis")] = 0.9
    scores[ISSUE_LABELS.index("3d")] = THRESHOLD  # exactly at the threshold
    scores[ISSUE_LABELS.index("dual axis")] = 0.49

    response = build_response(scores, "fake-v1")
    PredictionResponse(**response)  # raises if the contract is broken

    assert response["is_mock"] is False
    assert [item["category"] for item in response["issue_scores"]] == ISSUE_LABELS
    assert [item["category"] for item in response["warnings"]] == [
        "truncated axis",
        "3d",
    ]
    assert all(item["explanation"] for item in response["warnings"])


def test_build_response_without_warnings():
    response = build_response([0.2] * 12, "fake-v1")

    assert response["warnings"] == []


def test_predict_uses_the_model(monkeypatch):
    monkeypatch.setattr(main, "get_model", lambda: FakeModel([0.7] + [0.1] * 11))

    response = client.post(
        "/predict",
        files={"file": ("chart.png", create_image(), "image/png")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["is_mock"] is False
    assert data["model_version"] == "fake-v1"
    assert data["warnings"][0]["category"] == "3d"
    assert client.get("/health").json()["is_mock"] is False


def test_default_model_is_used_without_model_path(monkeypatch, tmp_path):
    monkeypatch.delenv("MODEL_PATH")
    monkeypatch.setattr(main, "ChartModel", lambda path: FakeModel([0.1] * 12))

    # No file in models/: the mock.
    monkeypatch.setattr(main, "DEFAULT_MODEL_PATH", tmp_path / "missing.keras")
    get_model.cache_clear()
    assert get_model() is None

    # A file in models/: the model.
    present = tmp_path / "model.keras"
    present.touch()
    monkeypatch.setattr(main, "DEFAULT_MODEL_PATH", present)
    get_model.cache_clear()
    assert get_model().version == "fake-v1"


@pytest.mark.skipif(not REAL_MODEL.exists(), reason="models/ has no trained model")
def test_predict_with_real_model(monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(REAL_MODEL))
    get_model.cache_clear()

    # The "with" block runs the startup, which loads the model.
    with TestClient(app) as real_client:
        health = real_client.get("/health").json()
        response = real_client.post(
            "/predict",
            files={"file": ("chart.jpg", create_image("JPEG"), "image/jpeg")},
        )

    assert health == {
        "status": "ok",
        "model_version": "model_multilabel_test",
        "is_mock": False,
    }
    assert response.status_code == 200
    data = response.json()
    assert data["is_mock"] is False
    assert len(data["issue_scores"]) == 12


def test_cors():
    response = client.options(
        "/predict",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 200
    assert (
        response.headers["access-control-allow-origin"]
        == "http://localhost:5173"
    )
