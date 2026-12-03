from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from chart_check.api import main
from chart_check.api.main import app, get_model, get_store
from chart_check.api.model_store import (
    ModelStore,
    UnknownModelError,
    name_models,
    split_gs_uri,
)
from chart_check.api.predictor import THRESHOLD, build_response
from chart_check.api.schemas import PredictionResponse
from chart_check.preprocessing import ISSUE_LABELS


client = TestClient(app)

REAL_MODEL = Path(__file__).parents[1] / "models" / "model_multilabel_test.keras"


@pytest.fixture(autouse=True)
def use_mock(monkeypatch):
    """Run every test with the mock, unless the test sets a model itself."""
    monkeypatch.setenv("MODEL_PATH", "")  # empty: mock, even if models/ has a file
    monkeypatch.delenv("MODELS_BUCKET", raising=False)  # no bucket unless a test sets one
    monkeypatch.delenv("DEFAULT_MODEL", raising=False)
    get_model.cache_clear()
    get_store.cache_clear()
    yield
    # The original function: a test may have replaced main.get_model.
    get_model.cache_clear()
    get_store.cache_clear()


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
    monkeypatch.setattr(main, "load_model", lambda path: FakeModel([0.1] * 12))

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


# ---------- Models from the bucket ----------

PREFIX = "data-chart-check/models/"
BUCKET_FILES = [
    PREFIX + "cnn_from_scratch/cnn_from_scratch_best.keras",
    PREFIX + "efficientnet_b0_dual_real/efficientnet_b0_dual_real_best.keras",
    PREFIX + "efficientnet_b0_dual_real/val_metrics.json",
    PREFIX + "efficientnet_b0_frozen_best.keras",
    PREFIX + "two_models/a.keras",
    PREFIX + "two_models/b.keras",
]


class FakeBlob:
    def __init__(self, name):
        self.name = name

    def download_to_filename(self, path):
        Path(path).write_bytes(b"model")


class FakeClient:
    """Stands in for google.cloud.storage.Client."""

    def __init__(self):
        self.downloads = 0

    def list_blobs(self, bucket, prefix):
        return [FakeBlob(name) for name in BUCKET_FILES if name.startswith(prefix)]

    def bucket(self, name):
        client = self

        class Bucket:
            def blob(self, path):
                client.downloads += 1
                return FakeBlob(path)

        return Bucket()


def fake_store(tmp_path, client=None):
    client = client or FakeClient()
    return ModelStore(
        "gs://charts_project/" + PREFIX,
        cache_dir=tmp_path,
        client_factory=lambda: client,
        loader=lambda path: FakeModel([0.9] + [0.1] * 11),
    )


def test_split_gs_uri():
    assert split_gs_uri("gs://b/x/y") == ("b", "x/y/")
    assert split_gs_uri("gs://b") == ("b", "")
    with pytest.raises(ValueError):
        split_gs_uri("/local/path")


def test_name_models():
    assert name_models(BUCKET_FILES, PREFIX) == {
        "a": PREFIX + "two_models/a.keras",
        "b": PREFIX + "two_models/b.keras",
        "cnn_from_scratch": PREFIX + "cnn_from_scratch/cnn_from_scratch_best.keras",
        "efficientnet_b0_dual_real": (
            PREFIX + "efficientnet_b0_dual_real/efficientnet_b0_dual_real_best.keras"
        ),
        "efficientnet_b0_frozen_best": PREFIX + "efficientnet_b0_frozen_best.keras",
    }


def test_store_downloads_each_model_once(tmp_path):
    client = FakeClient()
    store = fake_store(tmp_path, client)

    model = store.get("cnn_from_scratch")
    assert model.version == "cnn_from_scratch"
    assert store.get("cnn_from_scratch") is model
    assert (tmp_path / "charts_project" / BUCKET_FILES[0]).read_bytes() == b"model"
    assert client.downloads == 1

    # A new store (a restart) finds the file in the cache.
    fake_store(tmp_path, client).get("cnn_from_scratch")
    assert client.downloads == 1

    with pytest.raises(UnknownModelError):
        store.get("missing")


def test_models_without_bucket():
    assert client.get("/models").json() == {"models": [], "default": None}


def test_predict_with_unknown_bucket_model_without_bucket():
    response = client.post(
        "/predict?model=cnn_from_scratch",
        files={"file": ("chart.png", create_image(), "image/png")},
    )
    assert response.status_code == 404


def test_predict_with_bucket_model(monkeypatch, tmp_path):
    store = fake_store(tmp_path)
    monkeypatch.setattr(main, "get_store", lambda: store)

    names = client.get("/models").json()["models"]
    assert "efficientnet_b0_dual_real" in names

    response = client.post(
        "/predict?model=efficientnet_b0_dual_real",
        files={"file": ("chart.png", create_image(), "image/png")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["model_version"] == "efficientnet_b0_dual_real"
    assert data["is_mock"] is False

    response = client.post(
        "/predict?model=missing",
        files={"file": ("chart.png", create_image(), "image/png")},
    )
    assert response.status_code == 404

    # Without "model", the default model (here the mock) is still used.
    response = client.post(
        "/predict",
        files={"file": ("chart.png", create_image(), "image/png")},
    )
    assert response.json()["is_mock"] is True


def test_default_model_from_bucket(monkeypatch, tmp_path):
    store = fake_store(tmp_path)
    monkeypatch.setattr(main, "get_store", lambda: store)
    monkeypatch.setenv("DEFAULT_MODEL", "cnn_from_scratch")
    get_model.cache_clear()

    assert client.get("/models").json()["default"] == "cnn_from_scratch"
    response = client.post(
        "/predict",
        files={"file": ("chart.png", create_image(), "image/png")},
    )
    assert response.json()["model_version"] == "cnn_from_scratch"


def test_default_model_falls_back_to_mock(monkeypatch, tmp_path):
    class BrokenClient(FakeClient):
        def list_blobs(self, bucket, prefix):
            raise OSError("no credentials")

    monkeypatch.setattr(main, "get_store", lambda: fake_store(tmp_path, BrokenClient()))
    for name in ["cnn_from_scratch", "missing"]:
        monkeypatch.setenv("DEFAULT_MODEL", name)
        get_model.cache_clear()
        assert get_model() is None

    # A name that is not in the bucket, with a bucket that works.
    monkeypatch.setattr(main, "get_store", lambda: fake_store(tmp_path))
    get_model.cache_clear()
    assert get_model() is None


def test_load_url_model_downloads_once(monkeypatch, tmp_path):
    from chart_check.api import model_store

    source = tmp_path / "public" / "efficientnet_b0_misviz" / "best.pt"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"weights")
    loaded = []
    monkeypatch.setattr(model_store, "load_model", lambda path: loaded.append(path) or FakeModel([0.1] * 12))

    cache = tmp_path / "cache"
    model = model_store.load_url_model(source.as_uri(), cache_dir=cache)
    assert model.version == "efficientnet_b0_misviz"  # the folder, as in GET /models
    assert loaded[0].read_bytes() == b"weights"

    source.unlink()  # a second load must use the cache
    model_store.load_url_model(source.as_uri(), cache_dir=cache)
    assert loaded[1] == loaded[0]


def test_model_path_wins_over_default_model(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "get_store", lambda: fake_store(tmp_path))
    monkeypatch.setattr(main, "load_url_model", lambda url: FakeModel([0.1] * 12))
    monkeypatch.setenv("DEFAULT_MODEL", "cnn_from_scratch")
    monkeypatch.setenv("MODEL_PATH", "https://storage.googleapis.com/b/m/best.pt")
    get_model.cache_clear()
    assert get_model().version == "fake-v1"


def test_pytorch_checkpoint_with_nested_weights(tmp_path):
    torch = pytest.importorskip("torch")
    from chart_check.api.predictor import load_model

    path = tmp_path / "nested.pt"
    torch.save({"model_state_dict": _dual_head_state(torch), "epoch": 10}, path)
    assert len(load_model(path).scores(Image.new("RGB", (64, 64), "white"))) == 12


def test_name_models_includes_pytorch_and_skips_checkpoints():
    folder = PREFIX + "efficientnet_b0_misviz/"
    names = name_models(
        [
            folder + "best_efficientnet_dual.pt",
            folder + "history.csv",
            folder + ".ipynb_checkpoints/best_efficientnet_dual-checkpoint.pt",
        ],
        PREFIX,
    )
    assert names == {"efficientnet_b0_misviz": folder + "best_efficientnet_dual.pt"}


def test_pytorch_model(tmp_path):
    torch = pytest.importorskip("torch")
    from chart_check.api.predictor import TorchChartModel, load_model

    # A file with the right architecture and freshly initialized weights.
    path = tmp_path / "dual.pt"
    torch.save(_dual_head_state(torch), path)

    model = load_model(path)
    assert isinstance(model, TorchChartModel)
    assert model.version == "dual"

    scores = model.scores(Image.new("RGBA", (300, 120), (0, 0, 0, 0)))
    assert len(scores) == len(ISSUE_LABELS)
    assert all(0 <= score <= 1 for score in scores)
    PredictionResponse(**build_response(scores, model.version))


def _dual_head_state(torch):
    """The weights of the architecture TorchChartModel expects."""
    from torch import nn
    from torchvision.models import efficientnet_b0

    model = nn.Module()
    model.features = efficientnet_b0(weights=None).features
    model.head_binary = nn.Linear(1280, 1)
    model.head_issues = nn.Linear(1280, 12)
    return model.state_dict()


def test_pytorch_model_with_another_architecture_is_refused(tmp_path):
    torch = pytest.importorskip("torch")
    from chart_check.api.predictor import load_model

    path = tmp_path / "other.pt"
    torch.save({"fc.weight": torch.zeros(12, 10)}, path)
    with pytest.raises(RuntimeError):
        load_model(path)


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
