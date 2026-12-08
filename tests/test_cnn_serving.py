"""The CNN from scratch (real only) and the local models folder."""
from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from chart_check.api import main
from chart_check.api.cnn import NAME, CnnChartModel, prepare
from chart_check.api.model_store import LocalModels, UnknownModelError
from chart_check.api.predictor import ChartModel, load_model
from chart_check.api.schemas import PredictionResponse
from scripts.export_cnn import export, weights_sha256

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "")
    for name in ("MODELS_BUCKET", "DEFAULT_MODEL", "CHART_DETECTOR", "LOCAL_MODELS_DIR"):
        monkeypatch.delenv(name, raising=False)
    caches = (main.get_default_source, main.get_store, main.get_detector_source,
              main.get_local_models)
    for cache in caches:
        cache.cache_clear()
    yield
    for cache in caches:
        cache.cache_clear()


def small_cnn(name=NAME, outputs=13):
    """A tiny model with the CNN's input, output and name."""
    import keras

    inputs = keras.Input((224, 224, 3), name="chart_image")
    x = keras.layers.Conv2D(4, 3, use_bias=False, name="block_1_conv_1")(inputs)
    x = keras.layers.BatchNormalization(name="block_1_bn_1")(x)
    x = keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    return keras.Model(inputs, keras.layers.Dense(outputs, name="joint_logits")(x), name=name)


@pytest.fixture(scope="module")
def training_files(tmp_path_factory):
    """architecture.json and a .weights.h5 saved like the training's:
    compiled, so with the Adam state."""
    import keras

    model = small_cnn()
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    model.fit(np.random.rand(2, 224, 224, 3).astype("float32"),
              np.random.randint(0, 2, (2, 13)).astype("float32"), verbose=0)
    folder = tmp_path_factory.mktemp("training")
    (folder / "architecture.json").write_text(model.to_json())
    model.save_weights(folder / "best_binary.weights.h5")
    return folder, model


def test_export_joins_architecture_and_weights(training_files, tmp_path):
    folder, trained = training_files
    output = tmp_path / f"{NAME}.keras"
    fingerprint = export(folder / "architecture.json", folder / "best_binary.weights.h5",
                         output, expected_sha256=weights_sha256(trained))
    assert fingerprint == weights_sha256(trained)
    model = load_model(output)
    assert isinstance(model, CnnChartModel) and model.version == NAME
    batch = np.random.rand(1, 224, 224, 3).astype("float32")
    np.testing.assert_allclose(model.model(batch, training=False),
                               trained(batch, training=False), atol=1e-6)


def test_export_refuses_other_weights(training_files, tmp_path):
    folder, _ = training_files
    with pytest.raises(ValueError, match="fingerprint"):
        export(folder / "architecture.json", folder / "best_binary.weights.h5",
               tmp_path / "x.keras", expected_sha256="0" * 64)


def test_export_refuses_weights_of_another_architecture(training_files, tmp_path):
    import keras

    folder, _ = training_files
    other = keras.Sequential([keras.Input((4,)), keras.layers.Dense(13, name="joint_logits")])
    other.save_weights(tmp_path / "other.weights.h5")
    with pytest.raises(ValueError, match="no weights"):
        export(folder / "architecture.json", tmp_path / "other.weights.h5", tmp_path / "x.keras")


def test_other_keras_models_are_not_taken_for_the_cnn(tmp_path):
    path = tmp_path / "other.keras"
    small_cnn(name="something_else", outputs=12).save(path)
    assert isinstance(load_model(path), ChartModel)


def test_cnn_with_wrong_outputs_is_refused(tmp_path):
    path = tmp_path / "cnn.keras"
    small_cnn(outputs=12).save(path)
    with pytest.raises(ValueError, match="13"):
        load_model(path)


def test_prepare_keeps_proportions_on_white():
    # A wide black image: resized to 224 wide, centred between white bands.
    array = prepare(Image.new("RGB", (448, 224), "black"))
    assert array.shape == (224, 224, 3) and array.dtype == np.float32
    assert array[0].min() == 1.0 and array[-1].min() == 1.0
    assert array[112].max() == 0.0
    # Transparent pixels become white.
    assert np.allclose(prepare(Image.new("RGBA", (50, 50), (0, 0, 0, 0))), 1.0)


def test_response_reports_conditional_categories(tmp_path):
    path = tmp_path / f"{NAME}.keras"
    small_cnn().save(path)
    result = load_model(path).response(Image.new("RGB", (300, 200), "white"))
    PredictionResponse.model_validate(result)
    assert result["category_score_type"] == "conditional_on_misleading"
    assert result["model_version"] == NAME
    assert result["is_misleading"] == (result["binary_score"] >= 0.5)
    if not result["is_misleading"]:
        assert result["warnings"] == [] and result["top_categories"] == []


class FakeModel:
    version = "file"

    def response(self, image):
        from chart_check.api.predictor import build_response
        return build_response([0.1] * 12, self.version)


def local_folder(tmp_path, *names):
    for name in names:
        (tmp_path / name).mkdir()
        (tmp_path / name / f"{name}.keras").write_bytes(b"")
    return tmp_path


def test_local_models_are_named_after_their_folder(tmp_path):
    folder = local_folder(tmp_path, "cnn_from_scratch_real_only")
    (tmp_path / "empty").mkdir()
    (tmp_path / "two").mkdir()
    (tmp_path / "two" / "a.keras").write_bytes(b"")
    (tmp_path / "two" / "b.pt").write_bytes(b"")
    local = LocalModels(folder, loader=lambda path: FakeModel())
    assert list(local.names()) == ["cnn_from_scratch_real_only"]
    (tmp_path / "cnn_from_scratch_real_only" / "best_binary.weights.h5").write_bytes(b"")  # not a model file
    assert list(local.names()) == ["cnn_from_scratch_real_only"]
    assert local.get("cnn_from_scratch_real_only").version == "cnn_from_scratch_real_only"
    with pytest.raises(UnknownModelError):
        local.get("two")


def test_missing_local_folder_offers_nothing(tmp_path):
    assert LocalModels(tmp_path / "missing").names() == {}


def test_api_offers_and_uses_local_models(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCAL_MODELS_DIR", str(local_folder(tmp_path, "cnn_from_scratch_real_only")))
    monkeypatch.setattr("chart_check.api.model_store.load_model", lambda path: FakeModel())

    response = client.get("/models")
    assert response.status_code == 200
    assert response.json()["models"] == ["cnn_from_scratch_real_only"]

    buffer = BytesIO()
    Image.new("RGB", (224, 224), "white").save(buffer, format="PNG")
    response = client.post(
        "/predict?model=cnn_from_scratch_real_only",
        files={"file": ("chart.png", buffer.getvalue(), "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["model_version"] == "cnn_from_scratch_real_only"


def test_default_model_can_be_local(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCAL_MODELS_DIR", str(local_folder(tmp_path, "cnn_from_scratch_real_only")))
    monkeypatch.setenv("DEFAULT_MODEL", "cnn_from_scratch_real_only")
    monkeypatch.setattr("chart_check.api.model_store.load_model", lambda path: FakeModel())
    assert main.get_model().version == "cnn_from_scratch_real_only"
