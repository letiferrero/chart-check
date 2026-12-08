"""Tests of the complete experiment package (src/chart_check/experiments). No network."""
import ast
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))   # build_notebook

from chart_check.experiments import history, metrics, protocol, registry, stats, website  # noqa: E402


def random_predictions(seed=0, n=300):
    rng = np.random.default_rng(seed)
    targets = np.zeros((n, 13), dtype=np.float32)
    targets[:, 0] = rng.random(n) < 0.65
    misleading = targets[:, 0] == 1
    targets[misleading, 1 + rng.integers(0, 12, misleading.sum())] = 1
    targets[misleading, 1:] = np.maximum(targets[misleading, 1:], rng.random((misleading.sum(), 12)) < 0.08)
    probabilities = np.clip(0.6 * targets + 0.5 * rng.random((n, 13)) - 0.05, 0, 1)
    probabilities[:5, 0] = 0.5                                      # ties at the threshold
    return targets, probabilities


def test_binary_metrics_match_scikit_learn():
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    targets, probabilities = random_predictions()
    y, p = targets[:, 0], probabilities[:, 0]
    result = metrics.binary_metrics(y, p)
    assert result["macro_f1"] == pytest.approx(f1_score(y, p >= 0.5, average="macro"))
    assert result["roc_auc"] == pytest.approx(roc_auc_score(y, p))
    assert result["average_precision"] == pytest.approx(average_precision_score(y, p))
    assert result["tp"] + result["fp"] + result["fn"] + result["tn"] == len(y)


def test_category_metrics_match_scikit_learn():
    from sklearn.metrics import f1_score
    targets, probabilities = random_predictions(1)
    Y, P = targets[:, 1:], probabilities[:, 1:] >= 0.5
    result = metrics.multilabel_metrics(Y, probabilities[:, 1:])
    assert result["macro_f1"] == pytest.approx(f1_score(Y, P, average="macro", zero_division=0))
    assert result["micro_f1"] == pytest.approx(f1_score(Y, P, average="micro", zero_division=0))


def test_evaluate_conditions_categories_on_misleading_charts():
    targets, probabilities = random_predictions(2)
    result = metrics.evaluate(targets, probabilities)
    mask = targets[:, 0] == 1
    assert result["n_misleading"] == mask.sum()
    assert result["conditional"]["macro_f1"] == pytest.approx(
        metrics.multilabel_metrics(targets[mask, 1:], probabilities[mask, 1:])["macro_f1"])
    # categories of a chart called clean never count in the pipeline
    clean = probabilities.copy()
    clean[:, 0] = 0
    assert metrics.evaluate(targets, clean)["pipeline"]["micro_f1"] == 0


def test_ranking_metrics_on_a_small_case():
    Y = np.array([[1, 0, 0], [0, 1, 1], [1, 1, 0]], dtype=bool)
    P = np.array([[.9, .1, .2], [.8, .7, .1], [.3, .9, .1]])
    result = metrics.ranking_metrics(Y, P)
    assert result["hit_at_1"] == pytest.approx(2 / 3)
    assert result["images_two_labels"] == 2
    assert result["hit_at_2_any_two_labels"] == 1.0
    assert result["both_at_2_two_labels"] == 0.5


def test_paired_tests():
    targets, probabilities = random_predictions(3)
    same = stats.paired_bootstrap(targets, probabilities, probabilities, n=50)
    assert same["difference"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0
    assert stats.METRICS["binary macro-F1"](targets, probabilities) == pytest.approx(
        metrics.binary_metrics(targets[:, 0], probabilities[:, 0])["macro_f1"])
    assert stats.mcnemar(targets, probabilities, probabilities)["p_value"] == 1.0
    # 10 charts only the second model gets right: p = 2 / 2**10
    y = np.ones((10, 13))
    result = stats.mcnemar(y, np.zeros((10, 13)), np.ones((10, 13)))
    assert result["only second right"] == 10 and result["p_value"] == pytest.approx(2 / 2**10)


def test_protocol_checks_pass_and_targets_follow_the_labels():
    assert protocol.checks().passed.all()
    frame = protocol.real_manifest().query("split == 'test'")
    targets = protocol.targets(frame)
    assert targets.shape == (500, 13) and targets[:, 0].sum() == 345
    assert (targets[:, 0] == (targets[:, 1:].sum(1) > 0)).all()


def test_registry_lists_nine_models_with_hashes():
    assert len(registry.MODELS) == 9
    assert {(m.family, m.regime) for m in registry.MODELS.values()} == {
        (f, r) for f in registry.FAMILIES for r in registry.REGIMES}
    for model in registry.MODELS.values():
        assert len(model.checkpoint_sha256) == 64
        assert model.phases[-1].selected_epoch == model.selected_epoch or model.key == "efficientnet_B"
    assert set(registry.SERVED.values()) <= set(registry.MODELS)


def test_fetch_checks_the_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "CACHE", tmp_path)
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "file").write_bytes(b"chart")
    assert registry.fetch("a/file", registry.sha256_file(tmp_path / "a" / "file")).read_bytes() == b"chart"
    with pytest.raises(ValueError):
        registry.fetch("a/file", "0" * 64)


def test_history_columns_are_normalised(tmp_path, monkeypatch):
    files = {
        "keras.csv": pd.DataFrame({"epoch": [0, 1], "loss": [1.0, .8], "val_binary_macro_f1": [.5, .6],
                                   "val_category_macro_f1": [.1, .2]}),
        "effnet.csv": pd.DataFrame({"epoch": [0, 1], "train_binary_bce": [np.nan, .5],
                                    "train_category_bce_conditional": [np.nan, .2],
                                    "val_binary_macro_f1": [.6, .7], "val_category_macro_f1_conditional": [.2, .3]}),
    }
    for name, frame in files.items():
        frame.to_csv(tmp_path / name, index=False)
    monkeypatch.setattr(history, "fetch", lambda path: tmp_path / path)
    model = registry.Model("efficientnet", "C", "", "", "0" * 64, 1, phases=(
        registry.Phase("one", "effnet.csv", "synthetic", 1), registry.Phase("two", "effnet.csv", "real", None)))
    monkeypatch.setitem(registry.MODELS, "efficientnet_C", model)
    table = history.history("efficientnet_C")
    assert list(table.step) == [0, 1, 2, 3]                 # the second phase's epoch 0 comes after
    assert table.train_loss.iloc[1] == pytest.approx(.7)
    assert table.selected.tolist() == [False, True, False, False]
    cnn = registry.Model("cnn", "A", "", "", "0" * 64, 2, phases=(registry.Phase("p", "keras.csv", "synthetic", 2),))
    table = history.phase_table(cnn, cnn.phases[0])
    assert table.epoch.tolist() == [1, 2] and table.selected.tolist() == [False, True]


def test_cnn_loss_ignores_categories_of_clean_charts():
    pytest.importorskip("tensorflow")
    from chart_check.experiments import cnn
    y = np.zeros((2, 13), np.float32)
    y[0, 0], y[0, 3] = 1, 1
    logits = np.zeros((2, 13), np.float32)
    changed = logits.copy()
    changed[1, 1:] = 5.0                                   # the clean chart's category logits
    assert float(cnn.unweighted_joint_bce(y, logits)) == pytest.approx(2 * np.log(2), rel=1e-6)
    assert float(cnn.unweighted_joint_bce(y, changed)) == pytest.approx(float(cnn.unweighted_joint_bce(y, logits)))


def test_efficientnet_config_points_at_local_paths_without_backup(tmp_path, monkeypatch):
    from chart_check.experiments import launch
    monkeypatch.setattr(launch, "RUNS", tmp_path)
    config = json.loads(launch.efficientnet_config().read_text())
    assert config["backup"]["enabled"] is False
    assert not config["paths"]["cloud_backup_prefix"].startswith("gs://")
    assert config["paths"]["protocol_dir"] == str(protocol.PROTOCOL)
    assert (protocol.PROTOCOL / config["protocol"]["synthetic_package"]).is_dir()
    assert (protocol.PROTOCOL / config["protocol"]["real_package"]).is_dir()


def test_siglip_runner_redirects_paths_and_keeps_backups_local(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    monkeypatch.delenv("SIGLIP_BACKUP_URI", raising=False)
    from chart_check.experiments import siglip_runner
    monkeypatch.setattr(siglip_runner, "WORK", tmp_path)
    for name in ["real_only", "sequential", "run", "metrics"]:
        sys.modules.pop(name, None)
    real_only, sequential = siglip_runner.configure()
    try:
        assert real_only.ROOT.is_relative_to(tmp_path) and sequential.ROOT.is_relative_to(tmp_path)
        assert real_only.SPLIT_FILE.read_bytes() == (
            REPO / "results/siglip_shared_protocol/protocol/team_real_split.csv").read_bytes()
        assert sequential.MANIFEST == protocol.SYNTHETIC_PACKAGE / "manifests" / "synthetic_train_10k.jsonl"
        assert real_only.copy_to_drive(tmp_path / "x") is None    # no gcloud call
        assert (tmp_path / "siglip_data" / "raw_data").is_symlink()
    finally:
        for name in ["real_only", "sequential", "run", "metrics"]:
            sys.modules.pop(name, None)
        sys.path.remove(str(siglip_runner.SOURCE))


def test_notebook_builder_writes_valid_code(tmp_path, monkeypatch):
    builder = importlib.import_module("build_notebook")
    notebook = builder.notebook()
    assert notebook["nbformat"] == 4
    ids = [cell["id"] for cell in notebook["cells"]]
    assert len(ids) == len(set(ids))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    settings = "".join(notebook["cells"][1]["source"])
    assert "RERUN_INFERENCE = False" in settings and '"efficientnet": False' in settings


def test_drawn_pairs_differ_only_in_the_axis_and_ignore_the_caller_style():
    pytest.importorskip("matplotlib")
    from chart_check.experiments import drawn, plots
    pairs = drawn.pairs()
    assert len(pairs) == 18
    _, truncated, zero = pairs[0]
    assert truncated.size == zero.size and truncated.tobytes() != zero.tobytes()
    plots.style()                                       # the notebook's own style must not leak in
    assert drawn.pairs()[0][1].tobytes() == truncated.tobytes()


def test_temperature_scaling_recovers_the_temperature_and_keeps_decisions():
    rng = np.random.default_rng(0)
    true_logits = rng.normal(0, 2, 20_000)
    y = (rng.random(20_000) < website.sigmoid(true_logits)).astype(float)
    overconfident = 3.0 * true_logits                        # what an over-confident model outputs
    t = website.fit_temperature(overconfident, y)
    assert t == pytest.approx(3.0, rel=0.05)
    assert website.log_loss(overconfident / t, y) < website.log_loss(overconfident, y)
    assert website.ece(overconfident / t, y) < website.ece(overconfident, y)
    assert np.array_equal(website.sigmoid(overconfident / t) >= 0.5, website.sigmoid(overconfident) >= 0.5)


def test_calibration_table_has_one_column_per_quantity():
    targets, probabilities = random_predictions()
    data = {"siglip_C": {"targets": targets, "probabilities": probabilities}}
    table, curves = website.calibration(data, data, {"siglip_C": {"binary": 2.0, "categories": 1.5}})
    assert table.columns.is_unique
    assert table.loc["SigLIP C", "decisions changed"] == 0
    assert set(curves["SigLIP C"]) == {"raw", "T = 2.0"}


def test_agreement_and_truncated_warnings_count_charts():
    targets, probabilities = random_predictions()
    labels = protocol.labels()
    data = {k: {"probabilities": probabilities} for k in website.SERVED_KEYS}
    flipped = probabilities.copy()
    flipped[:50, 0] = 1 - flipped[:50, 0]                     # the CNN disagrees on the first 50
    data["cnn_B"] = {"probabilities": flipped}
    table = website.agreement(data, targets)
    disagree = int(((probabilities[:, 0] >= .5) != (flipped[:, 0] >= .5)).sum())
    assert table.loc["they disagree", "charts"] == disagree > 0
    assert table.loc["the three website models agree", "charts"] == len(targets) - disagree
    # with two of three identical, the majority vote is the SigLIP decision
    assert table.loc["all test charts", "majority vote accuracy"] == table.loc["all test charts", "SigLIP C accuracy"]
    warnings = website.truncated_warnings({k: {"probabilities": probabilities} for k in website.SERVED_KEYS},
                                          targets, labels)
    column = 1 + labels.index("truncated axis")
    expected = int(((probabilities[:, 0] >= .5) & (probabilities[:, column] >= .5) & (targets[:, column] == 1)).sum())
    assert warnings.iloc[0, 0] == expected


def test_command_line_lists_its_commands():
    from chart_check.experiments.__main__ import build_parser
    help_text = build_parser().format_help()
    for command in ["check", "report", "download", "rerun", "train"]:
        assert command in help_text
