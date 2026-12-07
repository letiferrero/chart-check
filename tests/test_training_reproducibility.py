"""What makes a run reusable and an export servable.

1. A run is identified by its data, not by file paths: the contents of the
   split and manifest files are part of the run name, and every run folder
   records the ordered charts and labels it trained and was scored on
   (``data_identity.json``). Resuming or skipping a folder checks them.
2. An exported model carries the preprocessing it was trained with, and the
   API applies it; files without that record keep their old preprocessing.
3. An export records the checkpoint rule that was really used.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("datasets")

import conftest  # noqa: E402
from test_training_runs import _tiny_siglip, _trained_tiny_classifier  # noqa: E402

from chart_check.preprocessing import ISSUE_LABELS, SQUARE_PADDING  # noqa: E402
from chart_check.training.config import ExperimentConfig, GpuProfile  # noqa: E402

CPU = GpuProfile()

# What chart_check.api.siglip.validate_metadata (branch JCPPNZ17/siglip-deploy)
# requires: a file that differs on any of these keys is refused there.
SIGLIP_V1_API_REQUIRES = {"format": "chart-check-siglip-tail-v1", "selection": "binary_macro_f1"}


def _config(tiny_arrow, tmp_path, **values) -> ExperimentConfig:
    """A smoke configuration on the tiny data, random weights."""
    base = dict(split="track2", smoke=True, smoke_charts=16, data_root=str(tiny_arrow),
                runs_root=str(tmp_path / "runs"), image_size=32, batch_size=8, pretrained=False)
    return ExperimentConfig(**{**base, **values})


def _write_manifest(path, misviz_indices) -> None:
    """A JSON-lines manifest of synthetic charts, like the team's 10k list."""
    path.write_text("".join(json.dumps({"misviz_index": i}) + "\n" for i in misviz_indices))


def _wide_picture():
    """A 400 x 100 picture with transparency: stretching and padding differ on it."""
    from PIL import Image

    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 256, size=(100, 400, 4), dtype=np.uint8), "RGBA")


# 1. A run is identified by its data -----------------------------------------------


def test_split_file_contents_name_the_run_not_its_path(tmp_path):
    csv = tmp_path / "team_real_split.csv"
    csv.write_text("image_id,split\nreal/test/0,train\nreal/test/1,test\n")
    first = ExperimentConfig(split="team_1708", team_split_csv=str(csv))
    name, digest = first.run_name, first.config_hash
    # Same path, same size, train and test members exchanged.
    csv.write_text("image_id,split\nreal/test/0,test\nreal/test/1,train\n")
    second = ExperimentConfig(split="team_1708", team_split_csv=str(csv))
    assert second.config_hash != digest
    assert second.run_name != name
    # The same contents somewhere else are the same run (runs move between machines).
    moved = tmp_path / "copy.csv"
    moved.write_text(csv.read_text())
    assert ExperimentConfig(split="team_1708", team_split_csv=str(moved)).run_name == second.run_name


def test_a_missing_split_file_is_an_error_not_an_empty_identity(tmp_path):
    config = ExperimentConfig(split="team_1708", team_split_csv=str(tmp_path / "absent.csv"))
    with pytest.raises(FileNotFoundError, match="absent.csv"):
        _ = config.run_name


def test_runs_without_input_files_keep_their_names():
    # Folders of runs made before this change must still be found.
    assert ExperimentConfig().run_name == "efficientnet_b0_track2_real_s42"
    reference = ExperimentConfig(model="siglip_base", selection="last", train_on_validation=True)
    assert reference.run_name == "siglip_base_track2_real_trainval_s42"
    assert ExperimentConfig().config_hash == ExperimentConfig(team_split_csv="unused.csv").config_hash


def test_a_changed_manifest_never_reuses_a_finished_run(tiny_arrow, tmp_path):
    from chart_check.training.experiment import Experiment

    manifest = tmp_path / "synthetic_train.jsonl"
    _write_manifest(manifest, range(1000, 1016))
    values = dict(model="cnn", recipe="synth_then_real", synthetic_pool=f"manifest:{manifest}")
    first_dir = Experiment(_config(tiny_arrow, tmp_path, **values), CPU).run()
    # Other charts under the same file name.
    _write_manifest(manifest, range(1016, 1032))
    second_dir = Experiment(_config(tiny_arrow, tmp_path, **values), CPU).run()
    assert second_dir != first_dir
    first = json.loads((first_dir / "data_identity.json").read_text())["parts"]
    second = json.loads((second_dir / "data_identity.json").read_text())["parts"]
    assert first["synthetic_train"] != second["synthetic_train"]
    assert first["real_test"] == second["real_test"]


@pytest.mark.parametrize("finished", [True, False])
def test_a_run_folder_refuses_other_charts_or_labels(tiny_arrow, tmp_path, monkeypatch, finished):
    from chart_check.training.data.sources import ArrowChartStore, metadata_frame
    from chart_check.training.experiment import Experiment

    config = _config(tiny_arrow, tmp_path, model="cnn", recipe="real")
    run_dir = Experiment(config, CPU).run()
    if not finished:
        (run_dir / "COMPLETE.json").unlink()  # interrupted: it would resume from last.pt
    # The same charts in another data folder, one test label changed.
    original = conftest._issues
    monkeypatch.setattr(conftest, "_issues", lambda i: ["3d"] if i == 35 else original(i))
    changed_root = conftest.build_tiny_arrow(tmp_path / "changed")
    test_labels = metadata_frame(ArrowChartStore(changed_root).real["track2_test"], ["key", "misleader"])
    assert list(test_labels.set_index("key").misleader["real_035"]) == ["3d"]  # the change happened
    other = _config(changed_root, tmp_path, model="cnn", recipe="real")
    assert other.run_name == config.run_name  # data_root is not part of the name
    with pytest.raises(RuntimeError, match="other charts or labels"):
        Experiment(other, CPU).run()


def test_a_folder_without_a_data_identity_is_refused(tiny_arrow, tmp_path):
    from chart_check.training.experiment import Experiment

    config = _config(tiny_arrow, tmp_path, model="cnn", recipe="real")
    run_dir = Experiment(config, CPU).run()
    (run_dir / "data_identity.json").unlink()
    with pytest.raises(RuntimeError, match="data_identity.json"):
        Experiment(config, CPU).run()


# 2. Exports are served with the training preprocessing ------------------------------


def test_efficientnet_export_is_served_with_the_training_preprocessing(tiny_arrow, tmp_path):
    from chart_check.api.predictor import TorchChartModel
    from chart_check.training.data.transforms import (
        ChartTransform,
        ResizeNormalize,
        white_background,
    )
    from chart_check.training.experiment import Experiment
    from chart_check.training.models.efficientnet import EfficientNetB0Classifier
    from chart_check.training.predict import ChartPredictor

    config = _config(tiny_arrow, tmp_path, model="efficientnet_b0", recipe="real", image_size=224)
    run_dir = Experiment(config, CPU).run()
    path = run_dir / "export" / f"{config.run_name}.pt"
    api = TorchChartModel(path)
    model = ChartPredictor.from_run(run_dir, device="cpu").model.eval()
    picture = _wide_picture()
    training_input = ChartTransform(model.preprocessor())(picture)
    stretched = ResizeNormalize(224)(white_background(picture))
    assert (training_input - stretched).abs().max() > 1  # guard: the picture tells the two apart
    np.testing.assert_allclose(api.prepare(picture), training_input.numpy(), rtol=0, atol=1e-6)
    with torch.no_grad():
        logits = model(training_input[None])
    np.testing.assert_allclose(api.scores(picture), torch.sigmoid(logits[0, 1:]).numpy(), atol=1e-5)
    # The merged API must retain both heads for preprocessing-aware exports.
    response = api.response(picture)
    expected_binary = torch.sigmoid(logits[0, 0]).item()
    assert response["binary_score"] == pytest.approx(expected_binary, abs=1e-5)
    assert response["is_misleading"] == (expected_binary >= 0.5)
    assert "category_score_type" not in response
    np.testing.assert_allclose(
        [item["score"] for item in response["issue_scores"]],
        torch.sigmoid(logits[0, 1:]).numpy(), atol=1e-5,
    )
    # An API that does not know the format cannot load it by mistake (and would stretch).
    saved = torch.load(path, map_location="cpu", weights_only=True)
    legacy_state = saved.get("model_state_dict", saved.get("state_dict", saved))
    with pytest.raises(RuntimeError):
        EfficientNetB0Classifier(pretrained=False).load_state_dict(legacy_state, strict=True)


def test_historical_state_dicts_keep_their_preprocessing(tmp_path):
    from chart_check.api.predictor import TorchChartModel
    from chart_check.training.data.transforms import ResizeNormalize, white_background
    from chart_check.training.models.efficientnet import EfficientNetB0Classifier

    path = tmp_path / "best_efficientnet_dual.pt"
    torch.save(EfficientNetB0Classifier(pretrained=False).state_dict(), path)
    picture = _wide_picture()
    expected = ResizeNormalize(224)(white_background(picture)).numpy()  # stretched, as before
    np.testing.assert_allclose(TorchChartModel(path).prepare(picture), expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("change", [
    {"format": "chart-check-efficientnet-dual-v9"},
    {"preprocessing": "stretch"},
    {"image_size": 32},
    {"category_order": list(reversed(ISSUE_LABELS))},
])
def test_api_refuses_an_export_it_cannot_serve_faithfully(tmp_path, change):
    from chart_check.api.predictor import EFFICIENTNET_FORMAT, TorchChartModel
    from chart_check.training.models.efficientnet import EfficientNetB0Classifier

    payload = {"format": EFFICIENTNET_FORMAT, "preprocessing": SQUARE_PADDING, "image_size": 224,
               "category_order": list(ISSUE_LABELS), "weights": EfficientNetB0Classifier(pretrained=False).state_dict()}
    torch.save(payload, tmp_path / "good.pt")
    TorchChartModel(tmp_path / "good.pt")  # guard: the unchanged file loads
    torch.save({**payload, **change}, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        TorchChartModel(tmp_path / "bad.pt")


def test_siglip_export_names_its_preprocessing_and_the_v1_api_refuses_it():
    from chart_check.training.models.siglip import api_tail_payload

    model = _trained_tiny_classifier(_tiny_siglip())
    payload = api_tail_payload(model.checkpoint_state(), model.hf_id, model.revision, selection="binary_macro_f1")
    assert payload["preprocessing"] == SQUARE_PADDING
    refused_on = [key for key, value in SIGLIP_V1_API_REQUIRES.items() if payload.get(key) != value]
    assert refused_on == ["format"]
    last = api_tail_payload(model.checkpoint_state(), model.hf_id, model.revision, selection="last_epoch")
    assert last["selection"] == "last_epoch"


# 3. Exports record the checkpoint rule that was used --------------------------------


@pytest.mark.parametrize(("selection", "train_on_validation", "rule"), [
    ("best", False, "binary_macro_f1"),
    ("last", True, "last_epoch"),
])
def test_exports_record_the_checkpoint_rule_used(tiny_arrow, tmp_path, selection, train_on_validation, rule):
    from chart_check.training.experiment import Experiment

    config = _config(tiny_arrow, tmp_path, model="efficientnet_b0", recipe="real", image_size=224,
                     selection=selection, train_on_validation=train_on_validation)
    run_dir = Experiment(config, CPU).run()
    payload = torch.load(run_dir / "export" / f"{config.run_name}.pt", map_location="cpu", weights_only=True)
    assert payload["selection"] == rule
    assert payload["trained_on_validation"] is train_on_validation


def test_siglip_export_of_a_last_epoch_run_says_so(tmp_path):
    from chart_check.training.export import Exporter

    model = _trained_tiny_classifier(_tiny_siglip())
    config = ExperimentConfig(model="siglip_base", selection="last", train_on_validation=True,
                              runs_root=str(tmp_path))
    run_dir = tmp_path / config.run_name
    run_dir.mkdir()
    config.to_json(run_dir / "config.json")
    torch.save({"model_state": model.checkpoint_state(), "category_order": list(ISSUE_LABELS),
                "stage": "real", "epoch": 4, "score": 0.5}, run_dir / "best.pt")
    payload = torch.load(Exporter(run_dir).export(), map_location="cpu", weights_only=True)
    assert payload["selection"] == "last_epoch"
    assert payload["trained_on_validation"] is True
    assert payload["selection"] != SIGLIP_V1_API_REQUIRES["selection"]  # so the v1 API refuses it
