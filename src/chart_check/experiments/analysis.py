"""The analyses of the complete notebook (sections 2-14), one function each.

Each function returns a table (pandas) or the data for a figure, so the notebook
cells only call them and show the result, and the same numbers can be produced
without the notebook (``python -m chart_check.experiments report``).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import history as H
from . import inference as I
from . import metrics as M
from . import protocol as P
from . import registry as R
from . import stats as S

TEST_IMAGES = 500

# The paired comparisons of section 13: (first, second), the difference is second − first.
PAIRS = [("cnn_B", "cnn_C"), ("efficientnet_B", "efficientnet_C"), ("siglip_B", "siglip_C"),
         ("cnn_A", "cnn_C"), ("efficientnet_A", "efficientnet_C"), ("siglip_A", "siglip_C"),
         ("efficientnet_C", "siglip_C"), ("cnn_C", "siglip_C"), ("cnn_C", "efficientnet_C"),
         ("cnn_B", "siglip_C"), ("cnn_B", "efficientnet_C")]


def _by_label(frame: pd.DataFrame) -> pd.DataFrame:
    frame.index = [R.MODELS[k].label for k in frame.index]
    return frame


# ---- section 4: preprocessing ----------------------------------------------------------

def example_chart():
    """(caption, PIL image): a real training chart if the data is there, else a drawn one
    with a transparent background (the case the white background is for)."""
    real = P.real_images("train")
    if real is not None:
        image_id, image = next(real)
        return f"original: {image_id} ({image.size[0]}×{image.size[1]})", image
    import matplotlib.pyplot as plt
    from PIL import Image

    figure, ax = plt.subplots(figsize=(6, 2.6))
    ax.bar(["2019", "2020", "2021", "2022"], [96, 97, 98.5, 99], color="#4c72b0")
    ax.set_ylim(95, 99.5)
    ax.set_title("A truncated axis")
    figure.patch.set_alpha(0)
    figure.canvas.draw()
    image = Image.fromarray(np.asarray(figure.canvas.buffer_rgba()))
    plt.close(figure)
    return f"original: drawn here, transparent ({image.size[0]}×{image.size[1]})", image


def preprocessing_panels(caption, image):
    """The chart through the three families' preprocessing: {title: array}, and a
    one-line description (shape, value range) per family."""
    from transformers import AutoImageProcessor

    processor = AutoImageProcessor.from_pretrained(I.SIGLIP_ID, revision=I.SIGLIP_REVISION)
    siglip = I.prepare_siglip(image, processor).permute(1, 2, 0).numpy()
    cnn, effnet = I.prepare_cnn(image), I.prepare_efficientnet(image)
    lines = [f"{name:12s} shape {array.shape}, values {array.min():.2f} … {array.max():.2f}"
             for name, array in [("CNN", cnn), ("EfficientNet", effnet), ("SigLIP", siglip)]]
    panels = {caption: np.asarray(image.convert("RGBA")),
              "CNN: 224×224, 0…1": cnn,
              "EfficientNet: 224×224, 0…255": effnet,
              "SigLIP: 384×384, −1…1 (shown rescaled)": (siglip + 1) / 2}
    return panels, lines


# ---- section 6: the nine models ----------------------------------------------------------

def checkpoints() -> pd.DataFrame:
    """Download (once) and verify the nine selected checkpoints; raises if a hash differs."""
    rows = []
    for model in R.MODELS.values():
        path = R.fetch(model.checkpoint, model.checkpoint_sha256)
        rows.append({"model": model.label, "checkpoint": model.checkpoint.split("/")[-1],
                     "MB": round(path.stat().st_size / 2**20, 1), "selected epoch": model.selected_epoch,
                     "SHA-256": model.checkpoint_sha256[:16] + "…", "verified": True})
    return pd.DataFrame(rows).set_index("model")


def predictions(split="test") -> dict:
    """The saved predictions of the nine models ({key: arrays}, None where not saved)."""
    return {key: I.saved_predictions(key, split) for key in R.MODELS}


def check_predictions(predictions) -> np.ndarray:
    """Every prediction file covers the same test charts in the same order, with the
    protocol's labels. Returns the labels (n, 13)."""
    frame = P.real_manifest().query("split == 'test'")
    reference = predictions["siglip_C"]
    for key, p in predictions.items():
        q = p["probabilities"]
        assert q.shape == (TEST_IMAGES, 13), key
        assert np.isfinite(q).all() and (q >= 0).all() and (q <= 1).all(), key
        assert list(p["image_ids"]) == list(reference["image_ids"]), f"{key}: different test images or order"
        assert np.array_equal(p["targets"], reference["targets"]), f"{key}: different labels"
    order = {image_id: n for n, image_id in enumerate(frame.image_id)}
    assert set(order) == set(reference["image_ids"])
    expected = P.targets(frame)[[order[i] for i in reference["image_ids"]]]
    assert np.array_equal(expected, reference["targets"]), "labels differ from the protocol"
    return reference["targets"]


# ---- sections 7-8: re-running and re-training -------------------------------------------

def rerun_inference(images=TEST_IMAGES) -> pd.DataFrame:
    """Run the nine checkpoints again on the first `images` real test charts and compare
    with the saved predictions (needs the real data)."""
    pairs = list(itertools.islice(P.real_images("test"), images))
    ids, charts = [p[0] for p in pairs], [p[1] for p in pairs]
    table = pd.DataFrame([I.compare(key, ids, charts) for key in R.MODELS]).set_index("model")
    assert (table["same decisions (binary)"] == 1).all() and (table["max |difference|"] < 1e-3).all()
    return table


def compare_retrained(predictions, retrained: dict) -> pd.DataFrame:
    """Headline test metrics of re-trained checkpoints ({key: path}) next to the recorded ones."""
    from . import launch as L

    rows = []
    for key, path in retrained.items():
        fresh = L.predict_test(key, path)
        for origin, p in [("recorded", predictions[key]), ("re-trained", fresh)]:
            rows.append({"model": R.MODELS[key].label, "run": origin,
                         **M.headline(M.evaluate(p["targets"], p["probabilities"]))})
    return pd.DataFrame(rows).set_index(["model", "run"])[
        ["binary macro-F1", "ROC-AUC", "category macro-F1", "Hit@1"]]


# ---- section 9: results -------------------------------------------------------------------

def results(predictions, targets) -> dict:
    """{key: headline metrics} on the test charts."""
    return {key: M.headline(M.evaluate(targets, p["probabilities"])) for key, p in predictions.items()}


def results_table(results) -> pd.DataFrame:
    return _by_label(pd.DataFrame(results).T)


INTERVAL_METRICS = ["binary macro-F1", "ROC-AUC", "category macro-F1"]


def bootstrap_intervals(predictions, targets, samples=2000, seed=42) -> dict:
    """95 % bootstrap intervals {(key, metric): (low, high)}, the same resamples for every model."""
    rng = np.random.default_rng(seed)
    resamples = [rng.integers(0, len(targets), len(targets)) for _ in range(samples)]
    functions = {"binary macro-F1": S.METRICS["binary macro-F1"],
                 "category macro-F1": S.METRICS["category macro-F1"],
                 "ROC-AUC": lambda t, q: M.roc_auc(t[:, 0], q[:, 0])}
    intervals = {}
    for key, p in predictions.items():
        for metric in ["binary macro-F1", "category macro-F1", "ROC-AUC"]:
            values = [functions[metric](targets[i], p["probabilities"][i]) for i in resamples]
            intervals[(key, metric)] = tuple(np.percentile(values, [2.5, 97.5]))
    return intervals


def intervals_table(results, intervals) -> pd.DataFrame:
    return pd.DataFrame({R.MODELS[k].label: {
        m: f"{results[k][m]:.3f} [{intervals[(k, m)][0]:.3f}, {intervals[(k, m)][1]:.3f}]"
        for m in INTERVAL_METRICS} for k in R.MODELS}).T


def validation_table(validation) -> pd.DataFrame:
    """Headline metrics on the real validation charts, where the predictions were saved."""
    return pd.DataFrame({
        R.MODELS[k].label: M.headline(M.evaluate(v["targets"], v["probabilities"]))
        for k, v in validation.items() if v is not None}).T[
        ["binary macro-F1", "ROC-AUC", "category macro-F1", "Hit@1"]]


# ---- sections 10-11: histories and categories ----------------------------------------------

def histories() -> dict:
    return {key: H.history(key) for key in R.MODELS}


def per_category_table(predictions, targets, labels) -> pd.DataFrame:
    """F1 per category on the truly misleading test charts, with the test support."""
    table = pd.DataFrame({
        R.MODELS[k].label: M.evaluate(targets, p["probabilities"])["conditional"]["per_category"]["f1"]
        for k, p in predictions.items()}, index=labels)
    table.insert(0, "test support", targets[targets[:, 0] == 1, 1:].sum(0).astype(int))
    return table


def ranking_table(predictions, targets) -> pd.DataFrame:
    return pd.DataFrame({R.MODELS[k].label: M.evaluate(targets, p["probabilities"])["ranking"]
                         for k, p in predictions.items()}).T


# ---- section 13: paired tests ------------------------------------------------------------------

def paired_comparisons(predictions, targets, pairs=PAIRS, samples=2000) -> pd.DataFrame:
    """Paired bootstrap of the macro-F1 differences and exact McNemar test, per pair."""
    rows = []
    for first, second in pairs:
        p1, p2 = predictions[first]["probabilities"], predictions[second]["probabilities"]
        row = {"comparison": f"{R.MODELS[second].label} vs {R.MODELS[first].label}"}
        for metric in ["binary macro-F1", "category macro-F1"]:
            b = S.paired_bootstrap(targets, p1, p2, metric, n=samples)
            row[f"Δ {metric}"] = b["difference"]
            row[f"95% CI ({metric})"] = f"[{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]"
        m = S.mcnemar(targets, p1, p2)
        row["only first right"], row["only second right"], row["McNemar p"] = (
            m["only first right"], m["only second right"], m["p_value"])
        rows.append(row)
    return pd.DataFrame(rows).set_index("comparison")


# ---- section 14: domain gap ---------------------------------------------------------------------

def domain_gap(histories, validation, results) -> pd.DataFrame:
    """Binary macro-F1 of the synthetic-only (A) models: synthetic validation vs real."""
    rows = []
    for family in R.FAMILIES:
        key = f"{family}_A"
        h = histories[key]
        synthetic = h[(h.validation == "synthetic") & h.selected].val_binary_macro_f1.iloc[-1]
        v = validation[key]
        rows.append({"model": R.MODELS[key].label,
                     "synthetic validation (selected epoch)": synthetic,
                     "real validation": M.evaluate(v["targets"], v["probabilities"])["binary"]["macro_f1"] if v else np.nan,
                     "real test": results[key]["binary macro-F1"]})
    gap = pd.DataFrame(rows).set_index("model")
    gap["gap (synthetic − real test)"] = gap["synthetic validation (selected epoch)"] - gap["real test"]
    return gap
