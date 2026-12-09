from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from chart_check.api import main
from chart_check.api.main import (
    app,
    get_default_source,
    get_detector_source,
    get_local_models,
    get_model,
    get_store,
)
from chart_check.api.model_store import (
    ModelStore,
    ModelStoreError,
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
    monkeypatch.delenv("CHART_DETECTOR", raising=False)
    monkeypatch.delenv("CHART_THRESHOLD", raising=False)
    monkeypatch.delenv("LOCAL_MODELS_DIR", raising=False)
    get_default_source.cache_clear()
    get_store.cache_clear()
    get_detector_source.cache_clear()
    get_local_models.cache_clear()
    yield
    get_default_source.cache_clear()
    get_store.cache_clear()
    get_detector_source.cache_clear()
    get_local_models.cache_clear()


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
    get_default_source.cache_clear()
    assert get_model() is None

    # A file in models/: the model.
    present = tmp_path / "model.keras"
    present.touch()
    monkeypatch.setattr(main, "DEFAULT_MODEL_PATH", present)
    get_default_source.cache_clear()
    assert get_model().version == "fake-v1"


@pytest.mark.skipif(not REAL_MODEL.exists(), reason="models/ has no trained model")
def test_predict_with_real_model(monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(REAL_MODEL))
    get_default_source.cache_clear()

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
    def __init__(self, client, name, generation):
        self.client = client
        self.name = name
        self.generation = generation

    def download_to_filename(self, path):
        current, content = self.client.objects[self.name]
        assert self.generation == current, "only the current generation exists"
        self.client.downloads += 1
        Path(path).write_bytes(content)


class FakeClient:
    """Stands in for google.cloud.storage.Client: {name: (generation, bytes)}."""

    def __init__(self):
        self.downloads = 0
        self.objects = {name: (1, b"model") for name in BUCKET_FILES}

    def replace(self, name, content):
        """Publish new bytes under the same name, as a new generation."""
        generation = self.objects[name][0] + 1
        self.objects[name] = (generation, content)

    def list_blobs(self, bucket, prefix):
        return [
            FakeBlob(self, name, generation)
            for name, (generation, _) in self.objects.items()
            if name.startswith(prefix)
        ]

    def bucket(self, name):
        client = self

        class Bucket:
            def blob(self, path, generation=None):
                return FakeBlob(client, path, generation)

            def get_blob(self, path):
                if path not in client.objects:
                    return None
                return FakeBlob(client, path, client.objects[path][0])

        return Bucket()


class BytesModel(FakeModel):
    """A fake model that remembers the bytes of the file it was loaded from."""

    def __init__(self, path):
        super().__init__([0.9] + [0.1] * 11)
        self.content = Path(path).read_bytes()


ALL_TEST_MODELS = ["a", "b", "cnn_from_scratch", "efficientnet_b0_dual_real", "efficientnet_b0_frozen_best"]


def fake_store(tmp_path, client=None, supported=ALL_TEST_MODELS):
    client = client or FakeClient()
    return ModelStore(
        "gs://charts_project/" + PREFIX,
        cache_dir=tmp_path,
        client_factory=lambda: client,
        loader=BytesModel,
        supported=supported,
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
    assert model.content == b"model"
    assert store.get("cnn_from_scratch") is model
    assert client.downloads == 1

    # A new store (a restart) finds the file in the cache.
    fake_store(tmp_path, client).get("cnn_from_scratch")
    assert client.downloads == 1

    with pytest.raises(UnknownModelError):
        store.get("missing")


def test_unsupported_models_are_not_offered(monkeypatch, tmp_path):
    # The default allowlist, with a bucket that also holds models the API
    # cannot serve (binary-only, other architecture, newer Keras).
    folder = "efficientnet_b0_keras_synth10k_to_real/deployment/"
    bucket = FakeClient()
    bucket.objects = {
        "cnn_from_scratch/cnn_from_scratch_best.keras": (1, b"binary"),
        "efficientnet_b0_dual_real/efficientnet_b0_dual_real_best.keras": (1, b"keras 3.15"),
        "siglip_base_224_misviz_1708_396_500_cpu/best_siglip_dual.pt": (1, b"siglip"),
        # Removed from the site: it did not give useful results.
        "efficientnet_b0_misviz_1708_396_500_cpu/best_efficientnet_dual.pt": (1, b"removed"),
        # Removed on 2026-12-07: the EfficientNet is being retrained.
        folder + "model.keras": (1, b"synth10k"),
        "siglip_sequential_10k_real_binary.pt": (1, b"siglip sequential"),
    }
    store = ModelStore(
        "gs://charts_models/",
        cache_dir=tmp_path,
        client_factory=lambda: bucket,
        loader=BytesModel,
    )
    monkeypatch.setattr(main, "get_store", lambda: store)

    assert client.get("/models").json()["models"] == [
        "siglip_sequential_10k_real_binary"
    ]
    for name in ["cnn_from_scratch", "efficientnet_b0_dual_real", "siglip_base_224_misviz_1708_396_500_cpu",
                 "efficientnet_b0_misviz_1708_396_500_cpu", "efficientnet_b0_keras_synth10k_to_real"]:
        response = client.post(
            f"/predict?model={name}",
            files={"file": ("chart.png", create_image(), "image/png")},
        )
        assert response.status_code == 404
    assert bucket.downloads == 0  # refused before downloading anything


def test_supported_models_can_be_set(monkeypatch):
    from chart_check.api.model_store import supported_models

    monkeypatch.setenv("SUPPORTED_MODELS", " a, b ,,")
    assert supported_models() == {"a", "b"}
    monkeypatch.delenv("SUPPORTED_MODELS")
    assert supported_models() == {"siglip_sequential_10k_real_binary", "cnn_from_scratch_real_only",
                                  "efficientnet_b0_sequential_10k_real"}
    for removed in ["efficientnet_b0_frozen_best", "efficientnet_b0_misviz_1708_396_500_cpu",
                    "efficientnet_b0_train_small_multilabel", "efficientnet_b0_keras_synth10k_to_real"]:
        assert removed not in supported_models()


def test_store_reloads_weights_replaced_in_the_bucket(tmp_path):
    client = FakeClient()
    store = fake_store(tmp_path, client)
    assert store.get("cnn_from_scratch").content == b"model"

    client.replace(BUCKET_FILES[0], b"new weights")
    store._listed_at = 0  # as if the listing were a minute old
    assert store.get("cnn_from_scratch").content == b"new weights"

    # After a restart (a new store), with the same persistent cache.
    assert fake_store(tmp_path, client).get("cnn_from_scratch").content == b"new weights"
    assert client.downloads == 2
    # Only the current generation is kept on disk.
    kept = list((tmp_path / "charts_project" / BUCKET_FILES[0]).iterdir())
    assert [folder.name for folder in kept] == ["2"]


def test_load_gs_model_follows_the_current_generation(monkeypatch, tmp_path):
    from chart_check.api import model_store

    client = FakeClient()
    monkeypatch.setattr(model_store, "_client", lambda: client)
    monkeypatch.setattr(model_store, "load_model", BytesModel)
    uri = "gs://charts_project/" + BUCKET_FILES[0]

    model = model_store.load_gs_model(uri, cache_dir=tmp_path)
    assert (model.version, model.content) == ("cnn_from_scratch", b"model")
    client.replace(BUCKET_FILES[0], b"new weights")
    assert model_store.load_gs_model(uri, cache_dir=tmp_path).content == b"new weights"


def test_old_unversioned_cache_file_is_replaced(tmp_path):
    client = FakeClient()
    old = tmp_path / "charts_project" / BUCKET_FILES[0]
    old.parent.mkdir(parents=True)
    old.write_bytes(b"stale")
    assert fake_store(tmp_path, client).get("cnn_from_scratch").content == b"model"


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
    get_default_source.cache_clear()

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
        get_default_source.cache_clear()
        assert get_model() is None

    # A name that is not in the bucket, with a bucket that works.
    monkeypatch.setattr(main, "get_store", lambda: fake_store(tmp_path))
    get_default_source.cache_clear()
    assert get_model() is None


@pytest.fixture
def model_server():
    """A local HTTP server for one file, with an ETag, like storage.googleapis.com."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    state = {"content": b"weights v1", "etag": '"v1"', "downloads": 0, "up": True}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("If-None-Match") == state["etag"]:
                self.send_response(304)
                self.end_headers()
                return
            state["downloads"] += 1
            self.send_response(200)
            self.send_header("ETag", state["etag"])
            self.send_header("Content-Length", str(len(state["content"])))
            self.end_headers()
            self.wfile.write(state["content"])

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{server.server_port}/efficientnet_b0_misviz/best.pt"
    yield state
    server.shutdown()


def test_load_url_model_revalidates_the_cache(monkeypatch, tmp_path, model_server):
    from chart_check.api import model_store

    monkeypatch.setattr(model_store, "load_model", BytesModel)
    cache = tmp_path / "cache"
    url = model_server["url"]

    model = model_store.load_url_model(url, cache_dir=cache)
    assert model.version == "efficientnet_b0_misviz"  # the folder, as in GET /models
    assert model.content == b"weights v1"

    # Unchanged on the server: answered with 304, not downloaded again.
    assert model_store.load_url_model(url, cache_dir=cache).content == b"weights v1"
    assert model_server["downloads"] == 1

    # New weights under the same link: the copy is replaced.
    model_server.update(content=b"weights v2", etag='"v2"')
    assert model_store.load_url_model(url, cache_dir=cache).content == b"weights v2"
    assert model_server["downloads"] == 2


def test_load_url_model_uses_the_copy_when_offline(monkeypatch, tmp_path):
    from chart_check.api import model_store

    import urllib.error
    import urllib.request

    def no_network(*args, **kwargs):
        raise urllib.error.URLError("network is unreachable")

    monkeypatch.setattr(model_store, "load_model", BytesModel)
    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    cache = tmp_path / "cache"
    unreachable = "http://127.0.0.1:1/efficientnet_b0_misviz/best.pt"

    # Without a copy: an error.
    with pytest.raises(model_store.ModelStoreError):
        model_store.load_url_model(unreachable, cache_dir=cache)

    # With a copy downloaded earlier: the copy, and a line in the log.
    target = cache / "127.0.0.1:1" / "efficientnet_b0_misviz" / "best.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"weights v1")
    assert model_store.load_url_model(unreachable, cache_dir=cache).content == b"weights v1"


def test_model_path_wins_over_default_model(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "get_store", lambda: fake_store(tmp_path))
    class FakeRemote:
        def __init__(self, url):
            self.url = url

        def get(self):
            return FakeModel([0.1] * 12)

    monkeypatch.setattr(main, "RemoteModel", FakeRemote)
    monkeypatch.setenv("DEFAULT_MODEL", "cnn_from_scratch")
    monkeypatch.setenv("MODEL_PATH", "https://storage.googleapis.com/b/m/best.pt")
    get_default_source.cache_clear()
    assert get_model().version == "fake-v1"


class ContentModel(BytesModel):
    """Scores that tell old weights (no warning) from new ones (one warning)."""

    def scores(self, image):
        return [0.9 if self.content == b"new weights" else 0.1] + [0.1] * 11


def predict_default():
    """POST /predict without a model: the default one."""
    response = client.post(
        "/predict",
        files={"file": ("chart.png", create_image(), "image/png")},
    )
    assert response.status_code == 200
    return response.json()


def test_default_model_requests_follow_replaced_weights(monkeypatch, tmp_path):
    bucket = FakeClient()
    store = ModelStore(
        "gs://charts_project/" + PREFIX,
        cache_dir=tmp_path,
        client_factory=lambda: bucket,
        loader=ContentModel,
        supported=ALL_TEST_MODELS,
    )
    monkeypatch.setattr(main, "get_store", lambda: store)
    monkeypatch.setenv("DEFAULT_MODEL", "cnn_from_scratch")

    assert predict_default()["warnings"] == []
    assert get_model() is get_model()  # loaded once, not on every request

    bucket.replace(BUCKET_FILES[0], b"new weights")
    store._listed_at = 0  # as if the listing were a minute old
    data = predict_default()
    assert data["model_version"] == "cnn_from_scratch"
    assert [warning["category"] for warning in data["warnings"]] == ["3d"]
    assert get_model().content == b"new weights"
    assert bucket.downloads == 2


def test_gs_model_path_follows_replaced_weights(monkeypatch, tmp_path):
    from chart_check.api import model_store

    bucket = FakeClient()
    monkeypatch.setattr(model_store, "_client", lambda: bucket)
    monkeypatch.setattr(model_store, "load_model", ContentModel)
    monkeypatch.setenv("MODELS_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("MODEL_PATH", "gs://charts_project/" + BUCKET_FILES[0])

    assert predict_default()["warnings"] == []
    remote = get_default_source().__self__
    bucket.replace(BUCKET_FILES[0], b"new weights")

    # Within the minute, the loaded weights are used without asking the bucket.
    assert predict_default()["warnings"] == []
    remote._checked_at = 0  # as if the last check were a minute old
    assert predict_default()["warnings"] != []
    assert bucket.downloads == 2


def test_url_model_path_is_revalidated(monkeypatch, tmp_path, model_server):
    from chart_check.api import model_store

    monkeypatch.setattr(model_store, "load_model", ContentModel)
    monkeypatch.setenv("MODELS_CACHE_DIR", str(tmp_path))
    # The local test server speaks http: the https link is answered by it.
    monkeypatch.setenv("MODEL_PATH", "https://storage.googleapis.com/b/efficientnet_b0_misviz/best.pt")
    remote = model_store.RemoteModel(model_server["url"])
    monkeypatch.setattr(main, "RemoteModel", lambda url: remote)

    first = get_model()
    assert first.content == b"weights v1"

    # Unchanged on the server (304): the same model, not loaded again.
    remote._checked_at = 0
    assert get_model() is first
    assert model_server["downloads"] == 1

    model_server.update(content=b"new weights", etag='"v2"')
    remote._checked_at = 0
    assert predict_default()["warnings"] != []
    assert model_server["downloads"] == 2


def test_store_keeps_the_previous_list_when_the_bucket_fails(tmp_path):
    bucket = FakeClient()
    store = fake_store(tmp_path, bucket)
    model = store.get("cnn_from_scratch")

    def broken(bucket_name, prefix):
        raise OSError("network is unreachable")

    bucket.list_blobs = broken
    store._listed_at = 0
    assert store.get("cnn_from_scratch") is model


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


def test_model_in_deployment_folder_is_named_after_the_folder_above():
    path = PREFIX + "models/efficientnet_b0_keras_synth10k_to_real/deployment/misleader_model.keras"
    names = name_models([path], PREFIX)
    assert names == {"efficientnet_b0_keras_synth10k_to_real": path}


def test_keras_model_with_binary_and_issues_heads(tmp_path):
    keras = pytest.importorskip("keras")
    from chart_check.api.predictor import load_model

    image = keras.Input((224, 224, 3), name="image")
    pooled = keras.layers.GlobalAveragePooling2D()(image)
    binary = keras.layers.Dense(1, activation="sigmoid", name="binary")(pooled)
    issues = keras.layers.Dense(len(ISSUE_LABELS), activation="sigmoid", name="issues")(pooled)
    path = tmp_path / "two_heads.keras"
    keras.Model(image, [binary, issues]).save(path)

    scores = load_model(path).scores(Image.new("RGB", (300, 120), "white"))
    assert len(scores) == len(ISSUE_LABELS)
    assert all(0.0 <= score <= 1.0 for score in scores)


@pytest.mark.parametrize(
    ("binary", "issues", "is_misleading", "warnings"),
    [
        (0.1, 0.9, False, 12),  # disagreement: negative binary, every category high
        (0.9, 0.1, True, 0),    # disagreement: positive binary, no category
        (0.9, 0.9, True, 12),   # agreement
    ],
)
def test_dual_head_response_keeps_both_outputs_separate(binary, issues, is_misleading, warnings):
    from chart_check.api.predictor import build_dual_response

    result = build_dual_response(binary, [issues] * 12, "efficientnet_b0_keras_synth10k_to_real")

    assert result["binary_score"] == binary
    assert result["is_misleading"] is is_misleading
    # The category head is reported as it is: never zeroed or rescaled.
    assert [item["score"] for item in result["issue_scores"]] == [issues] * 12
    assert len(result["warnings"]) == warnings
    # Not SigLIP's conditional categories.
    assert result.get("category_score_type") is None
    PredictionResponse(**result)


def _logit(probability):
    import math

    return math.log(probability / (1 - probability))


def test_keras_two_head_model_reports_its_binary_decision(tmp_path):
    keras = pytest.importorskip("keras")
    import numpy as np

    from chart_check.api.predictor import load_model, predict_response

    # Zero weights: the heads always give sigmoid(bias), here 0.1 and 0.9.
    image = keras.Input((224, 224, 3), name="image")
    pooled = keras.layers.GlobalAveragePooling2D()(image)
    binary = keras.layers.Dense(1, activation="sigmoid", name="binary")(pooled)
    issues = keras.layers.Dense(len(ISSUE_LABELS), activation="sigmoid", name="issues")(pooled)
    model = keras.Model(image, [binary, issues])
    model.get_layer("binary").set_weights([np.zeros((3, 1)), np.full(1, _logit(0.1))])
    model.get_layer("issues").set_weights([np.zeros((3, 12)), np.full(12, _logit(0.9))])
    path = tmp_path / "two_heads.keras"
    model.save(path)

    result = predict_response(load_model(path), Image.new("RGB", (300, 120), "white"))

    assert result["binary_score"] == pytest.approx(0.1, abs=1e-5)
    assert result["is_misleading"] is False
    assert all(item["score"] == pytest.approx(0.9, abs=1e-5) for item in result["issue_scores"])
    assert len(result["warnings"]) == 12
    PredictionResponse(**result)


def test_keras_single_head_model_has_no_binary_decision(tmp_path):
    keras = pytest.importorskip("keras")
    from chart_check.api.predictor import load_model, predict_response

    image = keras.Input((224, 224, 3))
    pooled = keras.layers.GlobalAveragePooling2D()(image)
    issues = keras.layers.Dense(len(ISSUE_LABELS), activation="sigmoid")(pooled)
    path = tmp_path / "one_head.keras"
    keras.Model(image, issues).save(path)

    result = predict_response(load_model(path), Image.new("RGB", (300, 120), "white"))
    assert "binary_score" not in result and "is_misleading" not in result


def test_pytorch_two_head_model_reports_its_binary_decision(tmp_path):
    torch = pytest.importorskip("torch")
    from chart_check.api.predictor import load_model, predict_response

    state = _dual_head_state(torch)
    for head, probability in [("head_binary", 0.1), ("head_issues", 0.9)]:
        state[f"{head}.weight"].zero_()
        state[f"{head}.bias"].fill_(_logit(probability))
    path = tmp_path / "dual.pt"
    torch.save(state, path)

    result = predict_response(load_model(path), Image.new("RGB", (300, 120), "white"))

    assert result["binary_score"] == pytest.approx(0.1, abs=1e-5)
    assert result["is_misleading"] is False
    assert all(item["score"] == pytest.approx(0.9, abs=1e-5) for item in result["issue_scores"])
    assert len(result["warnings"]) == 12
    PredictionResponse(**result)


def test_keras_model_with_two_heads_but_no_issues_head_is_refused(tmp_path):
    keras = pytest.importorskip("keras")
    from chart_check.api.predictor import load_model

    image = keras.Input((224, 224, 3))
    pooled = keras.layers.GlobalAveragePooling2D()(image)
    first = keras.layers.Dense(1, name="first")(pooled)
    second = keras.layers.Dense(len(ISSUE_LABELS), name="second")(pooled)
    path = tmp_path / "unnamed.keras"
    keras.Model(image, [first, second]).save(path)

    with pytest.raises(ValueError, match="issues"):
        load_model(path)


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


class FakeDetector:
    version = "fake-detector"

    def __init__(self, score):
        self._score = score

    def score(self, image):
        return self._score


def use_detector(monkeypatch, score):
    monkeypatch.setattr(main, "get_detector_source", lambda: lambda: FakeDetector(score))


def check_chart(image=None, content_type="image/png"):
    image = create_image() if image is None else image
    return client.post("/check-chart", files={"file": ("chart.png", image, content_type)})


def test_check_chart_without_detector():
    assert check_chart().status_code == 404


@pytest.mark.parametrize("score, is_chart", [(0.05, False), (0.2, True), (0.97, True)])
def test_check_chart_says_whether_it_is_a_chart(monkeypatch, score, is_chart):
    use_detector(monkeypatch, score)
    response = check_chart()
    assert response.status_code == 200
    data = response.json()
    assert data["is_chart"] is is_chart
    assert data["score"] == score
    assert data["threshold"] == main.DEFAULT_CHART_THRESHOLD
    assert data["model_version"] == "fake-detector"
    assert data["message"]


def test_check_chart_threshold_can_be_set(monkeypatch):
    use_detector(monkeypatch, 0.6)
    monkeypatch.setenv("CHART_THRESHOLD", "0.7")
    assert check_chart().json()["is_chart"] is False


def test_check_chart_refuses_other_files(monkeypatch):
    use_detector(monkeypatch, 0.9)
    assert check_chart(b"not an image", "text/plain").status_code == 415
    assert check_chart(b"not an image").status_code == 400


def test_check_chart_when_the_detector_cannot_be_downloaded(monkeypatch):
    def fail():
        raise ModelStoreError("offline")

    monkeypatch.setattr(main, "get_detector_source", lambda: fail)
    assert check_chart().status_code == 503


@pytest.mark.skipif(not REAL_MODEL.exists(), reason="no local model file")
def test_detector_refuses_an_issue_model():
    from chart_check.api.predictor import load_detector

    with pytest.raises(ValueError, match="one score"):
        load_detector(REAL_MODEL)


def predict_with_detector(monkeypatch, score):
    monkeypatch.setattr(main, "get_model", lambda: FakeModel([0.7] + [0.1] * 11))
    use_detector(monkeypatch, score)
    response = client.post("/predict", files={"file": ("chart.png", create_image(), "image/png")})
    assert response.status_code == 200
    return response.json()


def test_predict_refuses_an_image_that_is_not_a_chart(monkeypatch):
    data = predict_with_detector(monkeypatch, 0.05)
    assert data["is_chart"] is False
    assert data["issue_scores"] == [] and data["warnings"] == []
    assert data["chart_score"] == 0.05
    assert data["gate_version"] == "fake-detector"
    assert data["model_version"] == "fake-v1"
    assert data["message"]


def test_predict_analyzes_a_chart(monkeypatch):
    data = predict_with_detector(monkeypatch, 0.97)
    assert data["is_chart"] is True
    assert data["chart_score"] == 0.97
    assert len(data["issue_scores"]) == 12
    assert data["warnings"][0]["category"] == "3d"


def test_predict_analyzes_anyway_when_the_detector_fails(monkeypatch):
    def fail():
        raise ModelStoreError("offline")

    monkeypatch.setattr(main, "get_model", lambda: FakeModel([0.7] + [0.1] * 11))
    monkeypatch.setattr(main, "get_detector_source", lambda: fail)
    response = client.post("/predict", files={"file": ("chart.png", create_image(), "image/png")})
    assert response.status_code == 200
    assert len(response.json()["issue_scores"]) == 12


def test_predict_can_skip_the_chart_check(monkeypatch):
    # "Analyze anyway": the detector would refuse this image, the visitor insists.
    monkeypatch.setattr(main, "get_model", lambda: FakeModel([0.7] + [0.1] * 11))
    use_detector(monkeypatch, 0.05)
    response = client.post("/predict?skip_chart_check=true",
                           files={"file": ("chart.png", create_image(), "image/png")})
    assert response.status_code == 200
    data = response.json()
    assert len(data["issue_scores"]) == 12
    assert "is_chart" not in data


def test_startup_loads_the_other_models_of_the_bucket(tmp_path, monkeypatch):
    store = fake_store(tmp_path, supported=["a", "b", "cnn_from_scratch"])
    monkeypatch.setattr(main, "get_store", lambda: store)

    main._warm_models()

    assert list(store._loaded) == ["a", "b", "cnn_from_scratch"]


def test_startup_goes_on_when_the_bucket_cannot_be_read(tmp_path, monkeypatch):
    class BrokenClient(FakeClient):
        def list_blobs(self, bucket, prefix):
            raise OSError("no credentials")

    monkeypatch.setattr(main, "get_store", lambda: fake_store(tmp_path, BrokenClient()))

    main._warm_models()  # prints the error, raises nothing
