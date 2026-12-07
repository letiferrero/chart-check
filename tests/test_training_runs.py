"""Training end to end on the tiny Arrow data: experiments, resume, export, compare."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("datasets")

from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from chart_check.training.config import ExperimentConfig, GpuProfile  # noqa: E402
from chart_check.training.data.recipes import DataPart, Stage  # noqa: E402
from chart_check.training.labels import TARGET_NAMES  # noqa: E402
from chart_check.training.losses import MultiTaskLoss  # noqa: E402
from chart_check.training.models.cnn import SmallCNN  # noqa: E402
from chart_check.training.runtime import seed_everything  # noqa: E402
from chart_check.training.trainer import Trainer, TrainSettings  # noqa: E402

CPU = GpuProfile()  # name "cpu": tests never depend on the machine's GPU


def _config(tiny_arrow, tmp_path, **values) -> ExperimentConfig:
    """A smoke configuration on the tiny data, small pictures, random weights."""
    base = dict(split="track2", smoke=True, smoke_charts=16, data_root=str(tiny_arrow),
                runs_root=str(tmp_path / "runs"), image_size=32, batch_size=8, pretrained=False)
    return ExperimentConfig(**{**base, **values})


@pytest.mark.parametrize(("model", "recipe"), [("cnn", "synth_then_real"), ("efficientnet_b0", "real"),
                                               ("cnn", "mix")])
def test_experiment_smoke(tiny_arrow, tmp_path, model, recipe):
    from chart_check.training.experiment import Experiment

    config = _config(tiny_arrow, tmp_path, model=model, recipe=recipe, mix_ratio=2.0)
    run_dir = Experiment(config, CPU).run()
    for name in ("config.json", "audit.json", "history.csv", "best.pt", "last.pt", "metrics.json",
                 "predictions_val.parquet", "predictions_test.parquet", "COMPLETE.json"):
        assert (run_dir / name).exists(), name
    assert (run_dir / "export" / f"{config.run_name}.pt").exists()
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["charts"]["test"] == 8
    assert metrics["final_validation_domain"] == "real"
    stages = [s["stage"] for s in metrics["stages"]]
    assert stages == {"synth_then_real": ["synthetic", "real"], "real": ["real"], "mix": ["mix"]}[recipe]
    # A finished run is skipped (its files are not touched again).
    before = (run_dir / "metrics.json").stat().st_mtime_ns
    Experiment(config, CPU).run()
    assert (run_dir / "metrics.json").stat().st_mtime_ns == before


def test_changed_settings_never_reuse_a_folder(tiny_arrow, tmp_path):
    from chart_check.training.experiment import Experiment

    config = _config(tiny_arrow, tmp_path, model="cnn", recipe="real", name="fixed")
    Experiment(config, CPU).run()
    other = _config(tiny_arrow, tmp_path, model="cnn", recipe="real", name="fixed", seed=7)
    with pytest.raises(RuntimeError):
        Experiment(other, CPU).run()


def test_cpu_refuses_a_full_run(tiny_arrow, tmp_path):
    config = _config(tiny_arrow, tmp_path, model="cnn", recipe="real", smoke=False)
    with pytest.raises(RuntimeError):
        CPU.check(config)


def _toy_loaders(seed: int):
    """16 random pictures of 32 px, half misleading, as train / val loaders."""
    rng = np.random.default_rng(0)
    pictures = torch.tensor(rng.normal(size=(16, 3, 32, 32)), dtype=torch.float32)
    targets = torch.zeros(16, 13)
    targets[::2, 0] = 1
    targets[::2, 3] = 1
    data = TensorDataset(pictures, targets)
    generator = torch.Generator().manual_seed(seed)
    train = DataLoader(data, batch_size=4, shuffle=True, generator=generator)
    val = DataLoader(data, batch_size=8, shuffle=False, generator=torch.Generator().manual_seed(seed))
    return train, generator, val, targets.numpy()


def _fit(stage_dir, epochs: int, model_seed: int = 0, keep_last: bool = False):
    """Train a small CNN for ``epochs`` epochs in ``stage_dir``."""
    seed_everything(model_seed)
    model = SmallCNN(image_size=32)
    seed_everything(0)
    train, generator, val, val_targets = _toy_loaders(0)
    stage = Stage("real", [DataPart(train.dataset, False)], DataPart(val.dataset, False), epochs, 1e-3, 1e-3)
    trainer = Trainer(model, "cpu", "fp32", TrainSettings(patience=10 if not keep_last else 1, keep_last=keep_last), stage_dir,
                      MultiTaskLoss())
    return trainer.fit(stage, train, generator, val, val_targets)


def test_resume_gives_the_same_weights_as_an_uninterrupted_run(tmp_path):
    # A: 2 epochs in one go.
    _fit(tmp_path / "a", epochs=2)
    # B: 1 epoch, "crash" (stage not marked complete), then continue to 2
    # with a model built from another seed: last.pt must restore everything.
    _fit(tmp_path / "b", epochs=1)
    (tmp_path / "b" / "COMPLETE.json").unlink()
    _fit(tmp_path / "b", epochs=2, model_seed=123)
    a = torch.load(tmp_path / "a" / "last.pt", weights_only=True)
    b = torch.load(tmp_path / "b" / "last.pt", weights_only=True)
    assert a["epoch"] == b["epoch"] == 2
    for key, value in a["model_state"].items():
        torch.testing.assert_close(value, b["model_state"][key], rtol=0, atol=1e-6)
    assert [row["val_binary_macro_f1"] for row in a["history"]] == [row["val_binary_macro_f1"] for row in b["history"]]


def test_efficientnet_export_loads_in_the_api(tiny_arrow, tmp_path):
    from PIL import Image

    from chart_check.api.predictor import TorchChartModel
    from chart_check.training.data.transforms import ChartTransform
    from chart_check.training.experiment import Experiment
    from chart_check.training.models.efficientnet import EfficientNetB0Classifier

    config = _config(tiny_arrow, tmp_path, model="efficientnet_b0", recipe="real", image_size=224)
    run_dir = Experiment(config, CPU).run()
    path = run_dir / "export" / f"{config.run_name}.pt"
    api = TorchChartModel(path)  # strict=True inside
    # Same picture, same weights: our model, fed through the training
    # preprocessing (padded to a square), agrees with the API.
    ours = EfficientNetB0Classifier(pretrained=False)
    ours.load_state_dict(torch.load(path, weights_only=True)["weights"])
    ours.eval()
    picture = Image.fromarray((np.arange(60 * 80 * 3) % 251).astype(np.uint8).reshape(60, 80, 3))
    with torch.no_grad():
        logits = ours(ChartTransform(ours.preprocessor())(picture)[None])
    np.testing.assert_allclose(api.scores(picture), torch.sigmoid(logits[0, 1:]).numpy(), atol=1e-5)
    digest = (path.parent / f"{path.name}.sha256").read_text().split()[0]
    import hashlib

    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()


def _tiny_siglip():
    """A 3-block SigLIP with SigLIP base's width (768), random weights."""
    transformers = pytest.importorskip("transformers")
    config = transformers.SiglipVisionConfig(hidden_size=768, num_hidden_layers=3, num_attention_heads=12,
                                             intermediate_size=64, image_size=32, patch_size=16)
    torch.manual_seed(0)
    return transformers.SiglipVisionModel(config).eval()


def _trained_tiny_classifier(vision_model):
    from chart_check.training.models.siglip import SiglipClassifier

    model = SiglipClassifier("google/siglip-base-patch16-384", "41aec1c83b32e0a6fca20ad88ba058aa5b5ea394",
                             trainable_blocks=2, vision_model=vision_model, image_size=32)
    # Pretend training changed the tail and the heads.
    with torch.no_grad():
        for parameter in [*model.blocks.parameters(), *model.head_binary.parameters(),
                          *model.head_issues.parameters()]:
            parameter.add_(torch.randn_like(parameter) * 0.05)
    return model.eval()


def _team_tail(base):
    """The tail layout of the API (chart_check.api.siglip.make_tail)."""
    from torch import nn

    class Tail(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList(list(base.encoder.layers[-2:]))
            self.norm = base.post_layernorm
            self.pooler = base.head
            self.heads = nn.Sequential(nn.Dropout(0.1), nn.Linear(768, 13))

        def forward(self, hidden):
            for block in self.blocks:
                output = block(hidden, attention_mask=None)
                hidden = output[0] if isinstance(output, tuple) else output
            return self.heads(self.pooler(self.norm(hidden)))

    return Tail()


def _check_tail(make_tail):
    vision_model = _tiny_siglip()
    base = copy.deepcopy(vision_model)  # the API's own copy of the pinned base
    model = _trained_tiny_classifier(vision_model)
    payload = model.export_api_tail(selection="binary_macro_f1")
    assert payload["format"] == "chart-check-siglip-tail-v2"
    assert payload["model_state_dict"]["heads.1.weight"].shape == (13, 768)
    tail = make_tail(base).eval()
    tail.load_state_dict(payload["model_state_dict"], strict=True)
    pixels = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        hidden = base.embeddings(pixels)
        for block in base.encoder.layers[:-2]:
            output = block(hidden, attention_mask=None)
            hidden = output[0] if isinstance(output, tuple) else output
        api_logits = tail(hidden.half().float())
        our_logits = model(pixels)
    torch.testing.assert_close(api_logits, our_logits, rtol=0, atol=1e-5)


def test_siglip_export_matches_the_api_tail_layout():
    _check_tail(_team_tail)


def test_siglip_export_loads_with_the_api_make_tail():
    siglip_api = pytest.importorskip("chart_check.api.siglip")
    _check_tail(siglip_api.make_tail)


def test_compare_and_ensemble(tiny_arrow, tmp_path):
    from chart_check.training.compare import RunComparison, ensemble
    from chart_check.training.experiment import Experiment

    for seed in (42, 7):
        for recipe in ("real", "synth_then_real"):
            # Smoke runs never count in a comparison: name them like full runs.
            name = f"cnn_track2_{recipe}_s{seed}"
            Experiment(_config(tiny_arrow, tmp_path, model="cnn", recipe=recipe, seed=seed, name=name), CPU).run()
    comparison = RunComparison(tmp_path / "runs")
    table = comparison.table()
    assert len(table) == 4 and set(table.recipe) == {"real", "synth_then_real"}
    result = comparison.compare_setups("cnn_track2_synth_then_real", "cnn_track2_real", n=20)
    assert result["seeds"] == [7, 42]
    assert set(result["verdict"]) == {"caught_at_10pct", "hit_at_2", "binary_macro_f1"}
    names = [r.name for r in comparison.runs()][:2]
    metrics = ensemble(tmp_path / "runs", names, "ens")
    assert metrics["members"] == names
    assert "ens" in [r.name for r in RunComparison(tmp_path / "runs").runs()]


def test_keep_last_runs_every_epoch_and_keeps_the_final_weights(tmp_path):
    # patience 1 would stop a "best" run early; keep_last must ignore it.
    result = _fit(tmp_path / "k", epochs=4, keep_last=True)
    assert result.epochs_run == 4 and result.best_epoch == 4 and not result.stopped_early
    best = torch.load(tmp_path / "k" / "best.pt", weights_only=True)
    last = torch.load(tmp_path / "k" / "last.pt", weights_only=True)
    for key, value in best["model_state"].items():
        torch.testing.assert_close(value, last["model_state"][key], rtol=0, atol=0)
    assert len({row["learning_rates"] for row in last["history"]}) == 1  # constant rate


def test_train_on_validation_needs_last_and_adds_the_validation_charts(tiny_arrow, tmp_path):
    from chart_check.training.experiment import Experiment

    with pytest.raises(ValueError, match="selection='last'"):
        _config(tiny_arrow, tmp_path, model="cnn", train_on_validation=True)
    plain = _config(tiny_arrow, tmp_path, model="cnn", recipe="real")
    reference = _config(tiny_arrow, tmp_path, model="cnn", recipe="real", selection="last", train_on_validation=True)
    assert plain.run_name != reference.run_name
    run_dir = Experiment(reference, CPU).run()
    metrics = json.loads((run_dir / "metrics.json").read_text())
    split = Experiment(plain, CPU)._split()
    assert metrics["charts"]["train"] == len(split.train) + len(split.val)
    assert metrics["selection"].startswith("final epoch")


def test_reference_grid_uses_the_keras_protocol_and_readable_names():
    from chart_check.training.grid import ExperimentGrid

    configs = ExperimentGrid("reference").configs()
    assert len(configs) == 6  # 3 models x seeds 42, 7
    assert all(c.selection == "last" and c.train_on_validation for c in configs)
    assert configs[0].run_name == "efficientnet_b0_track2_real_trainval_s42"
    assert ExperimentConfig(model="cnn", recipe="real", split="track2").run_name == "cnn_track2_real_s42"


def test_grid_command_accepts_every_preset():
    from chart_check.training.__main__ import GRID_PRESETS, build_parser
    from chart_check.training.grid import ExperimentGrid

    assert sorted(GRID_PRESETS) == sorted(ExperimentGrid.PRESETS)
    args = build_parser().parse_args(["grid", "--preset", "reference", "--dry-run"])
    assert args.preset == "reference"


def test_predictor_scores_charts_like_the_run(tiny_arrow, tmp_path):
    from PIL import Image

    from chart_check.training.compare import RunComparison
    from chart_check.training.data.sources import ArrowChartStore
    from chart_check.training.experiment import Experiment
    from chart_check.training.predict import ChartPredictor

    run_dir = Experiment(_config(tiny_arrow, tmp_path, model="cnn", recipe="real"), CPU).run()
    predictor = ChartPredictor.from_run(run_dir, device="cpu")
    saved = RunComparison(tmp_path / "runs").predictions(run_dir.name).iloc[:4]
    test = ArrowChartStore(tiny_arrow).real["track2_test"]
    position = {key: i for i, key in enumerate(test["key"])}
    rows = predictor.predict([test[position[k]]["image"] for k in saved["key"]])
    assert list(rows.columns[:4]) == ["p_misleading", "warning", "top_issue_1", "top_issue_2"]
    assert rows.shape == (4, 4 + 12)
    # Same probabilities as the run's own test predictions.
    assert np.allclose(rows.p_misleading.to_numpy(), saved["p_is_misleading"].to_numpy(), atol=2e-3)
    # A file path works too.
    path = tmp_path / "chart.png"
    test[0]["image"].convert("RGB").save(path)
    assert predictor.predict([path]).index[0] == "chart.png"
    assert isinstance(Image.open(path), Image.Image)


def test_curated_labels_never_reach_the_test_charts(tiny_arrow, tmp_path):
    import pandas as pd

    from chart_check.training.data.sources import ArrowChartStore
    from chart_check.training.experiment import Experiment
    from chart_check.training.labels import TargetEncoder

    run_dir = Experiment(_config(tiny_arrow, tmp_path, model="cnn", recipe="real", label_version="v3"), CPU).run()
    test = pd.read_parquet(run_dir / "predictions_test.parquet")
    charts = ArrowChartStore(tiny_arrow).real["track2_test"]
    rows = {key: i for i, key in enumerate(charts["key"])}
    v1, v3 = TargetEncoder("v1"), TargetEncoder("v3")
    expected = np.stack([v1.encode(charts[rows[k]]["misleader"]) for k in test["key"]])
    curated = np.stack([v3.encode(charts[rows[k]]["misleader_v3"]) for k in test["key"]])
    # Guard: the fixture's v3 labels (first issue only) differ from v1 on some test charts.
    assert (expected != curated).any()
    assert np.array_equal(test[[f"y_{n}" for n in TARGET_NAMES]].to_numpy(), expected)


def test_paired_comparison_refuses_runs_scored_on_different_labels():
    import pandas as pd

    from chart_check.training.compare import paired_bootstrap

    frame = pd.DataFrame({"key": ["a", "b", "c", "d"], "group": [0, 1, 2, 3]})
    for k, name in enumerate(TARGET_NAMES):
        frame[f"y_{name}"] = np.int8([1, 0, 1, 0]) if k == 0 else np.int8([k == 1, 0, k == 2, 0])
        frame[f"p_{name}"] = np.float32([0.9, 0.2, 0.7, 0.1])
    other = frame.copy()
    other.loc[0, "y_" + TARGET_NAMES[1]] = 0  # one changed test label
    with pytest.raises(ValueError, match="different test labels"):
        paired_bootstrap(frame, other, n=5)


class _StubComparison:
    """RunComparison.seeds_of over a fixed list of run names."""

    def __init__(self, names: list[str]) -> None:
        from chart_check.training.compare import RunRecord

        self._records = [RunRecord(n, None, {}, {}) for n in sorted(names)]

    def runs(self):
        return self._records


def test_seeds_of_skips_smoke_runs_and_refuses_two_runs_of_one_seed():
    from chart_check.training.compare import RunComparison

    stub = _StubComparison(["cnn_track2_real_s42", "cnn_track2_real_s42_smoke", "cnn_track2_real_s7",
                            "cnn_track2_real_trainval_s42"])
    assert RunComparison.seeds_of(stub, "cnn_track2_real") == {42: "cnn_track2_real_s42", 7: "cnn_track2_real_s7"}
    stub = _StubComparison(["cnn_track2_real_s42", "cnn_track2_real_s42_habc123"])
    with pytest.raises(ValueError, match="two runs for seed 42"):
        RunComparison.seeds_of(stub, "cnn_track2_real")


def test_reference_protocol_audit_checks_train_against_test_only(tiny_arrow, tmp_path):
    from chart_check.training.experiment import Experiment

    config = _config(tiny_arrow, tmp_path, model="cnn", recipe="real", selection="last", train_on_validation=True)
    audit = json.loads((Experiment(config, CPU).run() / "audit.json").read_text())
    assert list(audit["pairs"]) == ["train/test"]
    assert audit["verdict"] == "ok"


class _SlowPrefixModel:
    """Just enough of SiglipClassifier for PrefixCache; counts prefix passes."""

    hf_id, revision, num_prefix_blocks = "stub/siglip", "r1", 2

    def __init__(self) -> None:
        self.calls = 0

    def preprocessor(self):
        class _Describe:
            def describe(self):
                return {"size": 4}
        return _Describe()

    def eval(self):
        return self

    def prefix_tokens(self, pixels):
        import time

        self.calls += 1
        time.sleep(0.2)  # long enough for the second thread to arrive mid-build
        return pixels.reshape(len(pixels), 2, -1)


class _CacheableCharts(torch.utils.data.Dataset):
    """Eight fixed 'charts' with keys, as ChartDataset exposes them."""

    cacheable = True

    def __init__(self) -> None:
        self.pixels = torch.arange(8 * 8, dtype=torch.float32).reshape(8, 8)

    def __len__(self) -> int:
        return 8

    def __getitem__(self, i):
        return self.pixels[i], torch.zeros(13)

    def metadata(self):
        import pandas as pd

        return pd.DataFrame({"key": [f"k{i}" for i in range(8)]})


def test_prefix_cache_is_built_once_when_two_runs_need_it_at_the_same_time(tmp_path):
    import threading

    from chart_check.training.models.siglip import PrefixCache

    model, charts, results = _SlowPrefixModel(), _CacheableCharts(), []
    threads = [threading.Thread(target=lambda: results.append(
        np.array(PrefixCache(tmp_path, model).tokens_for(charts, "cpu", batch_size=4)))) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert model.calls == 2  # 8 charts / batch 4 = 2 passes, built by one thread only
    expected = charts.pixels.reshape(8, 2, 4).numpy().astype(np.float16)
    assert all(np.array_equal(r, expected) for r in results)
