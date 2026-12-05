"""Real vs synthetic distribution analysis, on made-up vectors."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("scipy")

from chart_check.analysis.distribution import (  # noqa: E402
    DistributionGap,
    EmbeddedSample,
    benjamini_hochberg,
    chart_type_label,
)


def _sample(vectors: np.ndarray, prefix: str) -> EmbeddedSample:
    n = len(vectors)
    types = np.array(["bar chart", "line chart"] * (n // 2), dtype=str)
    return EmbeddedSample(vectors, types, np.array([f"{prefix}{i}" for i in range(n)], dtype=str))


def test_benjamini_hochberg_by_hand():
    # Sorted p: 0.01, 0.02, 0.03, 0.5 -> x 4 / rank: 0.04, 0.04, 0.04, 0.5.
    adjusted = benjamini_hochberg(np.array([0.03, 0.5, 0.01, 0.02]))
    np.testing.assert_allclose(adjusted, [0.04, 0.5, 0.04, 0.04])


def test_chart_type_label():
    assert chart_type_label(["bar chart"]) == "bar chart"
    assert chart_type_label("['bar chart', 'line chart']") == "bar chart + line chart"
    assert chart_type_label("pie chart") == "pie chart"


def test_same_distribution_looks_the_same():
    rng = np.random.default_rng(0)
    gap = DistributionGap(_sample(rng.normal(size=(120, 8)), "r"), _sample(rng.normal(size=(120, 8)), "s"),
                          permutations=50)
    report = gap.report()
    assert report["classifier_two_sample"]["auc"] < 0.65
    assert report["mmd"]["p_value"] > 0.05
    assert 0.35 < report["nearest_neighbours"]["synthetic_share"] < 0.65


def test_shifted_distribution_is_detected():
    rng = np.random.default_rng(0)
    shifted = rng.normal(size=(120, 8))
    shifted[:, 0] += 3
    gap = DistributionGap(_sample(rng.normal(size=(120, 8)), "r"), _sample(shifted, "s"), permutations=50)
    report = gap.report()
    assert report["classifier_two_sample"]["auc"] > 0.95
    assert report["mmd"]["p_value"] < 0.05
    assert report["ks_top10_components"][0]["different"]
    assert report["nearest_neighbours"]["ratio_to_chance"] < 0.7  # chance = 1
    assert set(report["classifier_two_sample"]["per_chart_type"]) == {"bar chart", "line chart"}
