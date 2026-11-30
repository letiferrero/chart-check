from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from chart_check.api.main import app


client = TestClient(app)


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
