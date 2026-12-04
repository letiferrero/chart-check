"""Data side of the training package: id map, splits, recipes, leak check."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("datasets")

from conftest import REAL_COUNTS, TINY_COUNTS  # noqa: E402

from chart_check.training.config import ExperimentConfig  # noqa: E402
from chart_check.training.data.recipes import Recipe, SyntheticPool  # noqa: E402
from chart_check.training.data.sources import ArrowChartStore, TeamIdMap, metadata_frame  # noqa: E402
from chart_check.training.data.splits import SplitAudit, SplitPlan, balanced_subsample  # noqa: E402


@pytest.fixture()
def store(tiny_arrow):
    return ArrowChartStore(tiny_arrow)


@pytest.fixture()
def tiny_map(store):
    # The tiny data has no missing chart and its own split sizes.
    return TeamIdMap.from_store(store, known_missing={}, expected_counts=REAL_COUNTS)


def test_store_counts(store):
    report = store.check(TINY_COUNTS)
    assert report["problems"] == []
    assert report["counts"]["real"]["track2_train"] == 32


def test_store_check_reports_wrong_counts(store):
    assert store.check()["problems"]  # the real sizes are not the tiny sizes


def test_team_id_rule_is_rank_within_the_split():
    # misviz 0..9: dev = 2, 5; val = 0, 7, 8; test = the rest.
    official = {i: "test" for i in range(10)}
    official.update({2: "dev", 5: "dev", 0: "val", 7: "val", 8: "val"})
    team_map = TeamIdMap(official, {"dev": 2, "val": 3, "test": 5})
    assert team_map.to_misviz_index("real/train/1") == 5
    assert team_map.to_misviz_index("real/validation/0") == 0
    assert team_map.to_misviz_index("real/test/2") == 4  # test = 1, 3, 4, 6, 9
    assert team_map.to_image_id(9) == "real/test/4"
    with pytest.raises(ValueError):
        team_map.to_misviz_index("real/test/5")
    with pytest.raises(ValueError):
        team_map.to_misviz_index("train/3")


def test_team_id_map_counts_are_checked():
    with pytest.raises(ValueError):
        TeamIdMap({0: "dev", 1: "val"}, {"dev": 1, "val": 1, "test": 1})


def test_missing_charts_keep_their_place(store):
    # Pretend misviz 99 (a test chart) could not be downloaded.
    counts = dict(REAL_COUNTS, test=REAL_COUNTS["test"] + 1)
    team_map = TeamIdMap.from_store(store, known_missing={99: "test"}, expected_counts=counts)
    assert team_map.to_image_id(99) == f"real/test/{REAL_COUNTS['test']}"
    with pytest.raises(ValueError):
        TeamIdMap.from_store(store, known_missing={3: "dev"}, expected_counts=REAL_COUNTS)


@pytest.mark.parametrize(("mode", "sizes"), [
    # Validation = fold 0 (groups 0, 5, 10... -> charts 0-1, 10-11, 20-21, 30-31).
    ("track1", {"train": 12, "val": 4, "test": 24}),
    ("track2", {"train": 24, "val": 8, "test": 8}),
    ("curve_1026", {"train": 18, "val": 6, "test": 8}),
    ("curve_2077", {"train": 24, "val": 8, "test": 8}),
    ("team_official", {"train": 6, "val": 10, "test": 24}),
])
def test_split_plan_sizes(store, mode, sizes):
    assert SplitPlan(mode).resolve(store).sizes() == sizes


def test_validation_fold_never_touches_test(store):
    parts = SplitPlan("track2").resolve(store)
    keys = {name: set(metadata_frame(getattr(parts, name), ["key"]).key) for name in ("train", "val", "test")}
    assert not keys["train"] & keys["val"]
    assert not (keys["train"] | keys["val"]) & keys["test"]


def test_team_1708_split_from_csv(store, tiny_map, tmp_path):
    csv = tmp_path / "team_real_split.csv"
    rows = ["image_id,split"]
    rows += [f"real/train/{i},train" for i in range(6)]
    rows += [f"real/validation/{i},validation" for i in range(10)]
    rows += [f"real/test/{i},{'test' if i < 8 else 'train'}" for i in range(24)]
    csv.write_text("\n".join(rows) + "\n")
    parts = SplitPlan("team_1708", team_split_csv=csv).resolve(store, team_map=tiny_map)
    assert parts.sizes() == {"train": 22, "val": 10, "test": 8}
    test_indices = set(metadata_frame(parts.test, ["misviz_index"]).misviz_index)
    assert test_indices == set(range(16, 24))  # real/test/0..7 = misviz 16..23


def test_team_csv_refuses_duplicates(tiny_map, tmp_path):
    csv = tmp_path / "bad.csv"
    csv.write_text("image_id,split\nreal/test/1,test\nreal/test/1,train\n")
    with pytest.raises(ValueError):
        tiny_map.read_split_csv(csv)


def test_audit_flags_a_shared_group(store):
    real = store.real["all"]
    # Charts 0 and 1 share group 0: one in train, one in test.
    report = SplitAudit({"train": real.select([0, 2]), "test": real.select([1, 3])}).run()
    assert report["pairs"]["train/test"]["shared_groups"] == 2
    assert report["verdict"] == "warning"
    clean = SplitAudit({"train": real.select([0, 1]), "test": real.select([2, 3])}).run()
    assert clean["verdict"] == "ok"


def test_balanced_subsample(store):
    sample = balanced_subsample(store.real["all"], 10, seed=1)
    labels = metadata_frame(sample, ["is_misleading"]).is_misleading
    assert len(sample) == 10 and labels.sum() == 5


@pytest.mark.parametrize(("recipe", "names"), [
    ("real", ["real"]),
    ("synth_only", ["synthetic"]),
    ("synth_then_real", ["synthetic", "real"]),
    ("mix", ["mix"]),
])
def test_recipe_stages(store, recipe, names):
    config = ExperimentConfig(model="cnn", recipe=recipe, mix_ratio=0.5)
    settings = config.resolve(on_gpu=True)
    split = SplitPlan("track2").resolve(store)
    pool = SyntheticPool("sample_11997", store) if config.uses_synthetic else None
    stages = Recipe(recipe, 0.5, 42).stages(split, pool, settings)
    assert [s.name for s in stages] == names
    last = stages[-1]
    assert last.validation_domain == ("synthetic" if recipe == "synth_only" else "real")
    if recipe == "mix":
        # 24 real training charts + round(0.5 * 24) synthetic ones.
        assert last.train_size == 36
        assert [p.is_synthetic for p in last.train] == [False, True]


def test_warmup_stage_freezes_the_encoder(store):
    config = ExperimentConfig(model="siglip_base", recipe="real")
    settings = config.resolve(on_gpu=True)
    stages = Recipe("real", 1.0, 42).stages(SplitPlan("track2").resolve(store), None, settings)
    assert [s.name for s in stages] == ["warmup", "real"]
    assert stages[0].freeze_encoder and stages[0].encoder_lr == 0


def test_manifest_pool(store, tmp_path):
    manifest = tmp_path / "synthetic_train_10k.jsonl"
    manifest.write_text('{"misviz_index": 1001}\n{"misviz_index": 1005}\n')
    pool = SyntheticPool(f"manifest:{manifest}", store)
    assert sorted(metadata_frame(pool.train(), ["misviz_index"]).misviz_index) == [1001, 1005]
