"""The three models on the website and the three changes their behaviour led to
(section 15 of the complete notebook): calibrated scores, "Analyze anyway" after
the chart detector, and the rule-based axis check.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import inference as I
from . import protocol as P
from . import registry as R

SERVED_KEYS = ["siglip_C", "efficientnet_C", "cnn_B"]   # SigLIP C is the default
CHART_DETECTOR = "chart_detector/efficientnet_b0_chart_detector_bin/deployment/chart_detector.keras"

# Measured once with chart_detector_refusals() on the 500 real test charts.
RECORDED_REFUSALS = {"refused": 20, "of which misleading": 19}

# Recorded results of the axis check (docs/axis_check.md): rules set on the real
# validation bar charts, then measured once on the real test bar charts.
AXIS_CHECK_RECORDED = pd.DataFrame({
    "bar charts": [36, 146, 175],
    "truncated found": ["18 of 18", "6 of 25", "10 of 31"],
    "flags on charts not labelled truncated": ["0 of 18", "3 of 121", "6 of 144"],
}, index=["drawn pairs (zero vs truncated)", "real validation", "real test"])


def served_temperatures() -> dict:
    """{key: {"binary": T, "categories": T}} as the website applies them."""
    from chart_check.api import cnn, efficientnet, siglip
    return {"siglip_C": siglip.TEMPERATURES, "efficientnet_C": efficientnet.TEMPERATURES,
            "cnn_B": cnn.TEMPERATURES}


# ---- 15.1 calibration ------------------------------------------------------------------------

def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=np.float64)))


def log_loss(z, y):
    """Binary cross-entropy of logits z against labels y (0/1)."""
    return float(np.mean(np.logaddexp(0, z) - y * z))


def fit_temperature(z, y):
    """The temperature T (0.25 … 20) with the lowest log-loss of z / T."""
    grid = np.exp(np.linspace(np.log(0.25), np.log(20), 2000))
    return float(grid[np.argmin([log_loss(z / t, y) for t in grid])])


def ece(z, y):
    """Expected calibration error of the decision, in confidence bins."""
    p = sigmoid(z)
    confidence = np.where(p >= 0.5, p, 1 - p)
    right = (p >= 0.5) == y
    bins = np.digitize(confidence, [0.6, 0.7, 0.8, 0.9, 0.99])
    return float(sum((bins == b).mean() * abs(right[bins == b].mean() - confidence[bins == b].mean())
                     for b in np.unique(bins)))


def _extreme(p):
    return (p >= 0.99) | (p <= 0.01)


def extreme_scores(predictions, targets, keys=SERVED_KEYS) -> pd.DataFrame:
    """How many raw scores are near-certain (≥ 0.99 or ≤ 0.01), and how many of those are wrong."""
    rows = []
    for key in keys:
        p, y = predictions[key]["probabilities"][:, 0], targets[:, 0] == 1
        wrong = (p >= 0.5) != y
        rows.append({"model": R.MODELS[key].label, "scores ≥ 0.99 or ≤ 0.01": int(_extreme(p).sum()),
                     "… of which wrong": int((_extreme(p) & wrong).sum()), "all wrong answers": int(wrong.sum())})
    return pd.DataFrame(rows).set_index("model")


def calibration(predictions, validation, temperatures=None):
    """Temperatures re-fitted on validation next to the website's, and their effect on test.
    Returns (table, curves for plots.reliability)."""
    temperatures = temperatures or served_temperatures()
    rows, curves = [], {}
    for key, served in temperatures.items():
        v, t = validation[key], predictions[key]
        zv, yv = logit(v["probabilities"][:, 0]), v["targets"][:, 0]
        zt, yt = logit(t["probabilities"][:, 0]), t["targets"][:, 0]
        misleading = yv == 1
        T = served["binary"]
        raw, scaled = sigmoid(zt), sigmoid(zt / T)
        wrong = (raw >= 0.5) != (yt == 1)
        rows.append({
            "model": R.MODELS[key].label,
            "T binary (website)": T, "T binary (re-fitted)": fit_temperature(zv, yv),
            "T categories (website)": served["categories"],
            "T categories (re-fitted)": fit_temperature(logit(v["probabilities"][misleading, 1:]).ravel(),
                                                        v["targets"][misleading, 1:].ravel()),
            "test log-loss raw": log_loss(zt, yt), "test log-loss scaled": log_loss(zt / T, yt),
            "test ECE raw": ece(zt, yt), "test ECE scaled": ece(zt / T, yt),
            "share of scores ≥0.99 or ≤0.01, raw": np.mean(_extreme(raw)),
            "share of scores ≥0.99 or ≤0.01, scaled": np.mean(_extreme(scaled)),
            "near-certain wrong answers, raw": int((wrong & _extreme(raw)).sum()),
            "near-certain wrong answers, scaled": int((wrong & _extreme(scaled)).sum()),
            "decisions changed": int(((raw >= .5) != (scaled >= .5)).sum())})
        curves[R.MODELS[key].label] = {"raw": (yt, raw), f"T = {T}": (yt, scaled)}
    return pd.DataFrame(rows).set_index("model"), curves


def agreement(predictions, targets, keys=SERVED_KEYS) -> pd.DataFrame:
    """Accuracy of SigLIP C and of a majority vote when the website models agree or not."""
    decisions = np.stack([predictions[k]["probabilities"][:, 0] >= 0.5 for k in keys], 1)
    truth = targets[:, 0] == 1
    agree = decisions.all(1) | (~decisions).all(1)
    majority = decisions.sum(1) >= 2
    return pd.DataFrame({
        "charts": [agree.sum(), (~agree).sum(), len(truth)],
        "SigLIP C accuracy": [(decisions[agree, 0] == truth[agree]).mean(),
                              (decisions[~agree, 0] == truth[~agree]).mean(), (decisions[:, 0] == truth).mean()],
        "majority vote accuracy": [(majority[agree] == truth[agree]).mean(),
                                   (majority[~agree] == truth[~agree]).mean(), (majority == truth).mean()],
    }, index=["the three website models agree", "they disagree", "all test charts"])


# ---- 15.2 chart detector ---------------------------------------------------------------------

def chart_detector_refusals(batch=32) -> dict:
    """Run the website's chart detector on the 500 real test charts (needs the real data):
    how many it refuses at the website's threshold, and how many of those are misleading."""
    from chart_check.api.main import DEFAULT_CHART_THRESHOLD
    from chart_check.api.predictor import ChartDetector
    from chart_check.preprocessing import prepare_image

    detector = ChartDetector(R.fetch(CHART_DETECTOR))
    images = [image for _, image in P.real_images("test")]
    scores = []
    for start in range(0, len(images), batch):
        pixels = np.stack([np.asarray(prepare_image(i), dtype=np.float32) for i in images[start:start + batch]])
        scores.append(np.clip(np.asarray(detector.model(pixels, training=False)).reshape(-1), 0, 1))
    refused = np.concatenate(scores) < DEFAULT_CHART_THRESHOLD
    targets = P.targets(P.real_manifest().query("split == 'test'"))
    return {"refused": int(refused.sum()), "of which misleading": int(targets[refused, 0].sum()),
            "charts": len(refused), "threshold": DEFAULT_CHART_THRESHOLD}


# ---- 15.3 truncated axes -----------------------------------------------------------------------

def _truncated_axis_column(labels):
    return 1 + labels.index("truncated axis")


def drawn_pairs_scores(pairs, labels, keys=SERVED_KEYS) -> pd.DataFrame:
    """The website models on drawn pairs (name, truncated, from zero): do they tell them apart?"""
    column = _truncated_axis_column(labels)
    rows = []
    for key in keys:
        model = I.load(key)
        t = model.predict([pair[1] for pair in pairs])
        z = model.predict([pair[2] for pair in pairs])
        warn_t = (t[:, 0] >= 0.5) & (t[:, column] >= 0.5)
        warn_z = (z[:, 0] >= 0.5) & (z[:, column] >= 0.5)
        rows.append({"model": R.MODELS[key].label,
                     "'misleading': truncated / from zero": f"{(t[:, 0] >= .5).sum()} / {(z[:, 0] >= .5).sum()}",
                     "'truncated axis' warning: truncated / from zero": f"{warn_t.sum()} / {warn_z.sum()}",
                     "pairs told apart (only the truncated one misleading)": int(((t[:, 0] >= .5) & (z[:, 0] < .5)).sum()),
                     "mean |change| of P(misleading)": float(np.abs(t[:, 0] - z[:, 0]).mean())})
        del model
    return pd.DataFrame(rows).set_index("model")


def truncated_warnings(predictions, targets, labels, keys=SERVED_KEYS) -> pd.DataFrame:
    """"Truncated axis" warnings as the website shows them (misleading ≥ 0.5 and the category
    ≥ 0.5) on the truly truncated test charts and on the others."""
    column = _truncated_axis_column(labels)
    truncated = targets[:, column] == 1
    rows = []
    for key in keys:
        p = predictions[key]["probabilities"]
        warn = (p[:, 0] >= 0.5) & (p[:, column] >= 0.5)
        rows.append({"model": R.MODELS[key].label,
                     f"warned, of the {truncated.sum()} truncated": int((warn & truncated).sum()),
                     "warned on other charts": int((warn & ~truncated).sum())})
    return pd.DataFrame(rows).set_index("model")


def axis_check_on_pairs(pairs) -> pd.DataFrame:
    """The rule-based axis check on drawn pairs: its answers for each kind of axis (needs Tesseract)."""
    from chart_check import axis_check

    found = pd.DataFrame([{"axis": axis, "answer": axis_check.check_axis(image).status}
                          for _, truncated, zero in pairs
                          for axis, image in [("truncated", truncated), ("from zero", zero)]])
    return pd.crosstab(found["axis"], found["answer"])
