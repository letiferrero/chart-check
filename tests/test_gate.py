"""Tests of the chart gate: splits, sources, threshold, files, report, API hook.

Nothing here downloads anything: SigLIP is replaced by a tiny random model of
the same class (transformers' SiglipVisionModel with 4 small blocks), and
Hugging Face datasets by in-memory rows.
"""

from __future__ import annotations

import copy
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from chart_check.api import gate as api_gate
from chart_check.api import main
from chart_check.api.schemas import PredictionResponse
from chart_check.gate.dataset import GateDataset
from chart_check.gate.embed import EmbeddingCache, FrozenSiglipEmbedder
from chart_check.gate.evaluate import GateReport, roc_auc, wilson_interval
from chart_check.gate.model import ChartGate, ZeroShotGate, threshold_for_false_reject_rate
from chart_check.gate.sources import (
    CHART,
    NOT_CHART,
    SPLITS,
    ImageSource,
    MisvizRealCharts,
    MisvizSynthCharts,
    RenderedTables,
    TextPages,
    _HubImages,
    assign_split,
    trim_padding,
)
from chart_check.preprocessing import ISSUE_LABELS

torch = pytest.importorskip("torch")


# ---------------------------------------------------------------- fixtures


class TinyProcessor:
    """Stands in for the SigLIP image processor: 32 x 32 pixels in [-1, 1]."""

    def __call__(self, images, return_tensors="pt"):
        arrays = [np.asarray(image.convert("RGB").resize((32, 32)), dtype=np.float32) / 127.5 - 1 for image in images]
        return {"pixel_values": torch.tensor(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()}


@pytest.fixture(scope="module")
def tiny_siglip():
    """A random SiglipVisionModel with the real architecture, 4 blocks of width 32."""
    from transformers import SiglipVisionConfig, SiglipVisionModel

    torch.manual_seed(0)
    config = SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                num_attention_heads=4, image_size=32, patch_size=8)
    return SiglipVisionModel(config).eval()


@pytest.fixture
def embedder(tiny_siglip):
    return FrozenSiglipEmbedder(model=copy.deepcopy(tiny_siglip), processor=TinyProcessor(), batch_size=2)


def picture(colour="white", size=(48, 40), box=None):
    """A small RGB picture, optionally with a black box drawn on it."""
    image = Image.new("RGB", size, colour)
    if box:
        image.paste("black", box)
    return image


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class FakeClassifier:
    """A classifier that is not SigLIP (like EfficientNet): 12 fixed scores."""

    version = "fake-v1"

    def scores(self, image):
        return [0.7] + [0.1] * 11


# ------------------------------------------------------------------ splits


def test_assign_split_is_deterministic_and_close_to_the_fractions():
    splits = [assign_split(f"group-{index}") for index in range(20_000)]
    assert splits == [assign_split(f"group-{index}") for index in range(20_000)]
    shares = {split: splits.count(split) / len(splits) for split in SPLITS}
    assert shares["train"] == pytest.approx(0.70, abs=0.015)
    assert shares["val"] == pytest.approx(0.15, abs=0.015)
    assert shares["test"] == pytest.approx(0.15, abs=0.015)
    with pytest.raises(ValueError):
        assign_split("x", fractions=(0.5, 0.5, 0.5))


def test_a_table_and_its_charts_share_a_split(tmp_path):
    # MisvizSynthCharts and RenderedTables both use the raw table id as group,
    # so a table never sits in train while its charts sit in test.
    table_id = "0029cc9d-680b-4295-97ed-9f140647bc2e"
    assert MisvizSynthCharts(tmp_path)._group({"table_id": table_id, "key": "s1"}) == table_id
    _write_table(tmp_path, f"NO_MISLEADER_BAR_CHART_{table_id}.csv", [("A", 1), ("B", 2)])
    (item,) = RenderedTables(tmp_path).iter_images()
    assert item.group == table_id and item.split == assign_split(table_id)


def test_trim_padding_removes_the_white_square_around_a_chart():
    padded = picture(size=(448, 448), box=(124, 174, 324, 274))  # 200 x 100 content
    trimmed = trim_padding(padded, margin=0.02)
    assert trimmed.size == (208, 108)  # content + 2 % of 200 on each side
    blank = picture(size=(50, 50))
    assert trim_padding(blank).size == (50, 50)


def test_real_charts_refuse_test_splits(tmp_path):
    for split in ("track2_test", "track1_test", "curve_test", "all"):
        with pytest.raises(ValueError):
            MisvizRealCharts(tmp_path, split=split)


# ----------------------------------------------------------------- sources


def _write_table(folder, name, rows):
    path = folder / name
    path.write_text("Entity,Value\n" + "".join(f"{label},{value}\n" for label, value in rows))
    return path


def test_rendered_tables_draw_each_table_once(tmp_path):
    uuid = "6f725e71-df73-4bd5-aa15-3d81740cc5a1"
    _write_table(tmp_path, f"NO_MISLEADER_BAR_CHART_{uuid}.csv", [("A", 1.5), ("B", 20000)])
    _write_table(tmp_path, f"INAPPROPRIATE_USE_PIE_CHART_PIE_CHART_{uuid}.csv", [("B", 2), ("A", 1)])
    _write_table(tmp_path, "NO_MISLEADER_LINE_CHART_04fea69f-634c-4853-a647-d15f757d2fb3.csv",
                 [(2000 + year, year) for year in range(12)])
    items = list(RenderedTables(tmp_path).iter_images())
    assert len(items) == 2  # the same table id under two file names is drawn once
    assert {item.label for item in items} == {NOT_CHART}
    assert f"table-{uuid}" in {item.id for item in items}
    assert all(item.image.mode == "RGB" and min(item.image.size) > 20 for item in items)
    # Same id, same look: drawing is deterministic.
    again = list(RenderedTables(tmp_path).iter_images())
    assert [np.asarray(a.image).sum() for a in items] == [np.asarray(b.image).sum() for b in again]


def test_text_pages_are_generated(tmp_path):
    items = list(TextPages(None, limit=2).iter_images())
    assert [item.id for item in items] == ["text-00000", "text-00001"]
    assert all(item.label == NOT_CHART for item in items)


class FakeHub:
    """Stands in for HubParquet: rows sorted by class, like many Hub datasets."""

    def __init__(self, rows):
        self._rows = rows

    def rows(self, columns):
        yield from self._rows


class SortedHubSource(_HubImages):
    name = "fake_hub"
    label = NOT_CHART

    def prepare(self):
        # A ClassLabel column: integer labels, names in the parquet metadata.
        self.class_names = ["a", "b", "c"]
        colours = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
        rows = []
        for label, colour in enumerate(colours):
            for shade in range(10):
                image = Image.new("RGB", (8, 8), tuple(max(0, value - shade) for value in colour))
                rows.append({"image": {"bytes": png_bytes(image), "path": None}, "label": label})
        # A duplicate picture on another row (as in ChartQA, one row per question).
        rows.insert(1, dict(rows[0]))
        self.hub = FakeHub(rows)


def test_hub_sources_take_an_equal_share_per_class_and_skip_duplicates():
    source = SortedHubSource(limit=6)
    items = list(source.iter_images())
    assert len(items) == 6
    # 2 per class although the rows come sorted by class.
    colours = [item.image.getpixel((0, 0)) for item in items]
    assert sum(colour[0] > 200 for colour in colours) == 2
    assert sum(colour[1] > 200 for colour in colours) == 2
    assert len({item.id for item in items}) == 6
    # The description (gate.json) records what was taken per class.
    assert source.describe()["classes"] == {"a": 2, "b": 2, "c": 2}


def test_hub_source_keeps_only_the_kept_classes():
    source = SortedHubSource(limit=None)
    source.prepare()
    source.kept_classes = {"b"}
    items = list(source.iter_images())
    assert len(items) == 10
    assert all(item.image.getpixel((0, 0))[1] > 200 for item in items)


class ListSource(ImageSource):
    """A source from a list of pictures."""

    name = "list_source"
    label = CHART

    def __init__(self, images, limit=None):
        super().__init__(limit)
        self.images = images

    def records(self):
        for index, image in enumerate(self.images):
            yield f"pic:{index}", f"group-{index}", image


def test_dataset_build_writes_pictures_and_a_manifest_once(tmp_path):
    dataset = GateDataset(tmp_path)
    source = ListSource([picture(size=(900, 300)), picture("gray")])
    rows = dataset.build(source)
    assert [row.id for row in rows] == ["pic:0", "pic:1"]
    assert (tmp_path / rows[0].path).name == "pic_0.jpg"
    with Image.open(tmp_path / rows[0].path) as stored:
        assert stored.format == "JPEG" and max(stored.size) == 640  # long side capped
    assert dataset.read() == rows
    assert not list(tmp_path.rglob("*.part"))
    description = json.loads((tmp_path / "manifest" / "list_source.source.json").read_text())
    assert sum(description["counts"].values()) == 2

    # Built already: not read again unless forced.
    source.images = []
    assert dataset.build(source) == rows
    assert dataset.build(source, force=True) == []


def test_embedding_cache_resumes(tmp_path, embedder):
    dataset = GateDataset(tmp_path)
    rows = dataset.build(ListSource([picture(box=(0, 0, 10, 10)), picture("gray"), picture("blue")]))
    cache = EmbeddingCache(tmp_path / "embeddings")
    cache.check_meta(embedder.describe())
    assert cache.embed_source(embedder, dataset, rows, chunk_size=2) == 3
    assert cache.embed_source(embedder, dataset, rows, chunk_size=2) == 0  # all cached
    vectors = cache.load(rows)
    assert vectors.shape == (3, 32)
    np.testing.assert_allclose(vectors[0], embedder.embed([dataset.open_image(rows[0])])[0], atol=1e-6)
    with pytest.raises(ValueError):
        cache.check_meta({**embedder.describe(), "revision": "main"})


# ------------------------------------------------------- the shared prefix


def test_gate_from_classifier_prefix_equals_full_pass(tiny_siglip, embedder):
    from chart_check.api.siglip import SiglipChartModel

    # The classifier: same base, but its last two blocks are fine-tuned
    # (make_tail trains them in place). Its prefix stays the original one.
    classifier = object.__new__(SiglipChartModel)
    classifier.processor = TinyProcessor()
    classifier.base = copy.deepcopy(tiny_siglip)
    with torch.no_grad():
        for parameter in classifier.base.encoder.layers[-2:].parameters():
            parameter.add_(0.3)

    image = picture("white", box=(5, 5, 30, 20))
    full = embedder.embed([image])
    shared = embedder.embed_from_prefix(classifier.prefix(image))
    np.testing.assert_allclose(shared, full, atol=1e-5)
    # The fine-tuned blocks would give another vector: the gate must not use them.
    tuned = FrozenSiglipEmbedder(model=classifier.base, processor=TinyProcessor()).embed([image])
    assert not np.allclose(tuned, full, atol=1e-3)


def _gate(dim, threshold, sign=1.0, version="chart-gate-test"):
    """A gate whose score is high for pictures whose embedding points along +coef."""
    rng = np.random.default_rng(0)
    return ChartGate(coef=(sign * rng.normal(size=dim)).astype(np.float32), intercept=0.0,
                     threshold=threshold, metadata={"version": version})


def test_runtime_shares_the_prefix_with_a_siglip_classifier(tiny_siglip, embedder):
    from chart_check.api.siglip import SiglipChartModel

    classifier = object.__new__(SiglipChartModel)
    classifier.version = "siglip-tiny"
    classifier.processor = TinyProcessor()
    classifier.base = copy.deepcopy(tiny_siglip)
    calls = {"prefix": 0, "from_prefix": 0}
    original_prefix = classifier.prefix

    def counted_prefix(image):
        calls["prefix"] += 1
        return original_prefix(image)

    def from_prefix(hidden):
        calls["from_prefix"] += 1
        return 0.8, [0.7] + [0.1] * 11

    classifier.prefix = counted_prefix
    classifier.predict_from_prefix = from_prefix
    classifier.predict = lambda image: pytest.fail("the prefix must not be computed twice")

    runtime = api_gate.GateRuntime(_gate(32, threshold=0.0), embedder)
    result = runtime.respond(classifier, picture(box=(2, 2, 20, 20)))
    assert calls == {"prefix": 1, "from_prefix": 1}
    checked = PredictionResponse(**result)
    assert checked.is_chart is True and checked.is_misleading is True
    assert checked.chart_score == pytest.approx(runtime.score(picture(box=(2, 2, 20, 20))), abs=1e-4)


# --------------------------------------------------------------- the model


def test_threshold_keeps_false_rejects_at_or_below_the_target():
    scores = np.linspace(0.0, 1.0, 300)  # 300 validation charts
    threshold = threshold_for_false_reject_rate(scores, 0.01)
    assert threshold == scores[3]  # floor(0.01 * 300) = 3 charts may be rejected
    assert (scores < threshold).sum() == 3
    # With ties at the threshold, the tied charts are accepted.
    tied = np.array([0.1, 0.2, 0.2, 0.2, 0.9])
    assert threshold_for_false_reject_rate(tied, 0.25) == 0.2
    assert threshold_for_false_reject_rate(tied, 0.0) == 0.1  # nothing rejected
    with pytest.raises(ValueError):
        threshold_for_false_reject_rate([], 0.01)


def test_gate_file_round_trip(tmp_path):
    gate = _gate(768, threshold=0.42)
    gate.metadata["sources"] = [{"name": "misviz_real", "licence": "academic use"}]
    path = gate.save(tmp_path / "gate")
    assert path.name == "gate.npz" and (tmp_path / "gate" / "gate.json").exists()
    loaded = ChartGate.load(tmp_path / "gate")
    x = np.random.default_rng(1).normal(size=(5, 768))
    np.testing.assert_allclose(loaded.scores(x), gate.scores(x), rtol=1e-6)
    assert loaded.threshold == 0.42 and loaded.version == "chart-gate-test"
    assert loaded.metadata["sources"][0]["name"] == "misviz_real"
    stored = json.loads((tmp_path / "gate" / "gate.json").read_text())
    assert stored["embedder"]["revision"] == "41aec1c83b32e0a6fca20ad88ba058aa5b5ea394"

    # A gate for another SigLIP revision is refused.
    other = json.loads((tmp_path / "gate" / "gate.json").read_text())
    other["embedder"]["revision"] = "main"
    with np.load(path) as data:
        arrays = {key: data[key] for key in data.files}
    arrays["metadata"] = np.array(json.dumps(other))
    np.savez(tmp_path / "other.npz", **arrays)
    with pytest.raises(ValueError, match="another SigLIP base"):
        ChartGate.load(tmp_path / "other.npz")


def test_fit_sets_the_threshold_on_validation_real_charts():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    direction = rng.normal(size=64)

    def sample(n_charts, n_others):
        charts = rng.normal(size=(n_charts, 64)) + 0.8 * direction
        others = rng.normal(size=(n_others, 64)) - 0.8 * direction
        return np.vstack([charts, others]), np.array([1] * n_charts + [0] * n_others)

    train_x, train_y = sample(200, 300)
    val_x, val_y = sample(100, 150)
    gate = ChartGate.fit(train_x, train_y, val_x, val_y, val_y == 1, target_frr=0.05, c_grid=(0.1, 1.0))
    val_scores = gate.scores(val_x)
    assert (val_scores[val_y == 1] < gate.threshold).mean() <= 0.05
    assert gate.metadata["head"]["C"] in (0.1, 1.0)
    assert len(gate.metadata["selection"]["trials"]) == 2
    with pytest.raises(ValueError):
        ChartGate.fit(train_x, np.ones(len(train_y)), val_x, val_y, val_y == 1)


def test_zero_shot_prefers_the_closest_prompts():
    text = np.eye(4, 8)  # prompts 0, 1 = charts; 2, 3 = others
    baseline = ZeroShotGate(text, logit_scale=10.0, logit_bias=-5.0,
                            prompts=["a chart", "a bar chart", "a photo", "a document"], n_chart_prompts=2)
    images = np.array([[1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0, 0]], dtype=np.float32)
    scores = baseline.scores(images)
    assert scores[0] > 0.9 > 0.1 > scores[1]


# -------------------------------------------------------------- the report


def test_roc_auc_and_wilson_interval_match_hand_computed_values():
    assert roc_auc([1, 1, 0, 0], [0.9, 0.4, 0.5, 0.1]) == 0.75  # 3 of 4 pairs ordered
    assert roc_auc([1, 0], [0.5, 0.5]) == 0.5  # a tie counts half
    assert np.isnan(roc_auc([1, 1], [0.2, 0.3]))
    low, high = wilson_interval(0, 10)
    assert low == 0.0 and high == pytest.approx(0.2775, abs=1e-4)
    low, high = wilson_interval(5, 10)
    assert (low, high) == (pytest.approx(0.2366, abs=1e-4), pytest.approx(0.7634, abs=1e-4))


def test_gate_report_counts_errors_per_source():
    labels = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    scores = [0.9, 0.8, 0.3, 0.95, 0.2, 0.1, 0.6, 0.05, 0.2, 0.7, 0.1]
    sources = ["misviz_real"] * 3 + ["misviz_synth"] * 2 + ["imagenette"] * 3 + ["tables"] * 3
    report = GateReport.compute("trained head", labels, scores, sources, threshold=0.5)

    assert report.confusion == {"chart_accepted": 3, "chart_rejected": 2,
                                "other_accepted": 2, "other_rejected": 4}
    assert report.rate("misviz_real") == pytest.approx(1 / 3)   # 0.3 rejected
    assert report.rate("misviz_synth") == pytest.approx(1 / 2)  # 0.2 rejected
    assert report.rate("imagenette") == pytest.approx(1 / 3)    # 0.6 accepted
    assert report.rate("tables") == pytest.approx(1 / 3)        # 0.7 accepted
    assert [result.source for result in report.per_source] == [
        "misviz_real", "misviz_synth", "imagenette", "tables"]
    assert report.false_reject_rate == pytest.approx(2 / 5)
    assert report.false_accept_rate == pytest.approx(2 / 6)
    # 5 x 6 = 30 pairs; a chart scores above the other in 25 of them, ties
    # in 1 (0.2 vs 0.2, half a pair): AUC = 25.5 / 30.
    assert report.roc_auc == pytest.approx(25.5 / 30)
    markdown = report.to_markdown()
    assert "| misviz_real | chart | 3 | false reject | 1 | 33.33% |" in markdown
    assert json.loads(json.dumps(report.to_dict()))["false_accept_rate"] == pytest.approx(1 / 3)


# --------------------------------------------------------------------- API


@pytest.fixture
def api(monkeypatch):
    """The API with a fake classifier; each test sets the gate itself."""
    monkeypatch.setattr(main, "get_model", lambda: FakeClassifier())
    monkeypatch.delenv("CHART_GATE_PATH", raising=False)
    api_gate.get_gate.cache_clear()
    yield TestClient(main.app)
    api_gate.get_gate.cache_clear()


def upload(client, image=None):
    buffer = io.BytesIO()
    (image or picture(size=(64, 64), box=(10, 10, 40, 50))).save(buffer, format="PNG")
    response = client.post("/predict", files={"file": ("upload.png", buffer.getvalue(), "image/png")})
    assert response.status_code == 200, response.text
    return response.json()


def test_api_rejects_an_upload_that_is_not_a_chart(api, monkeypatch, embedder):
    # threshold 1.0: no score can reach it, every upload is rejected.
    monkeypatch.setattr(main, "get_gate", lambda: api_gate.GateRuntime(_gate(32, threshold=1.0), embedder))
    body = upload(api)
    checked = PredictionResponse(**body)
    assert checked.is_chart is False
    assert body["issue_scores"] == [] and body["warnings"] == []
    assert body["message"].startswith("This doesn't look like a chart")
    assert 0 <= body["chart_score"] < 1
    assert body["gate_version"] == "chart-gate-test"
    assert body["model_version"] == "fake-v1"


def test_api_passes_charts_on_to_the_classifier(api, monkeypatch, embedder):
    monkeypatch.setattr(main, "get_gate", lambda: api_gate.GateRuntime(_gate(32, threshold=0.0), embedder))
    body = upload(api)
    checked = PredictionResponse(**body)
    assert checked.is_chart is True
    assert [item["category"] for item in body["issue_scores"]] == ISSUE_LABELS
    assert body["warnings"][0]["category"] == "3d"
    assert body["gate_version"] == "chart-gate-test"


def test_api_without_a_gate_answers_as_before(api):
    assert api_gate.get_gate() is None
    body = upload(api)
    assert "is_chart" not in body and "chart_score" not in body
    assert len(body["issue_scores"]) == 12
    assert "chart_gate" not in api.get("/health").json()


def test_a_broken_gate_does_not_block_the_classifier(api, monkeypatch, embedder):
    runtime = api_gate.GateRuntime(_gate(32, threshold=0.5), embedder)

    def broken(image):
        raise RuntimeError("out of memory")

    runtime.embed = broken
    monkeypatch.setattr(main, "get_gate", lambda: runtime)
    body = upload(api)
    assert "is_chart" not in body and len(body["issue_scores"]) == 12


def test_get_gate_loads_the_file_named_by_chart_gate_path(api, monkeypatch, tmp_path, embedder):
    path = _gate(32, threshold=0.3, version="chart-gate-20261204").save(tmp_path / "gate")
    monkeypatch.setattr(api_gate, "FrozenSiglipEmbedder", lambda **kwargs: embedder)
    monkeypatch.setenv("CHART_GATE_PATH", str(path))
    api_gate.get_gate.cache_clear()
    runtime = api_gate.get_gate()
    assert runtime.version == "chart-gate-20261204" and runtime.threshold == 0.3
    assert api.get("/health").json()["chart_gate"] == "chart-gate-20261204"


def test_rejected_response_schema_refuses_scores():
    with pytest.raises(ValueError):
        PredictionResponse(model_version="m", is_mock=False, disclaimer="d", is_chart=False,
                           issue_scores=[{"category": "3d", "score": 0.1}], warnings=[])


def test_cli_parses_limits():
    from chart_check.gate.__main__ import build_parser, make_sources

    args = build_parser().parse_args(["build", "--real", "all", "--imagenet", "300", "--rvl", "0",
                                      "--data-root", "x", "--tables-dir", "y"])
    assert args.real is None and args.imagenet == 300 and args.chartqa == 0
    names = [type(source).__name__ for source in make_sources(args)]
    # A limit of 0 leaves a source out (ChartQA is off by default).
    assert "RvlCdipDocuments" not in names and "ChartQAImages" not in names
    assert names[0] == "MisvizRealCharts"
