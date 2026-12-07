"""Metrics of the training package.

``team_metrics`` re-implements the team's ``evaluate`` (recorded
``metrics.py`` of the SigLIP experiments). The expected numbers below were
computed once with the team's own file on the same fixture, so the two
implementations agree.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")

from chart_check.training.evaluate import (  # noqa: E402
    Evaluator,
    hit_at_k,
    recall_at_fpr,
    team_metrics,
    threshold_at_fpr,
)


def fixture_arrays() -> tuple[np.ndarray, np.ndarray]:
    """16 charts x 13 outputs, built from arithmetic only (no random numbers)."""
    n = 16
    targets = np.zeros((n, 13), dtype=np.float32)
    probabilities = np.zeros((n, 13), dtype=np.float32)
    for i in range(n):
        misleading = i % 2 == 1 or i in (4, 10)
        targets[i, 0] = float(misleading)
        if misleading:
            targets[i, 1 + (i * 5) % 12] = 1
            if i % 4 == 1:
                targets[i, 1 + (i * 3 + 1) % 12] = 1
        for j in range(13):
            probabilities[i, j] = ((i * 7 + j * 3) % 11) / 10 + 0.01 * j
        probabilities[i, 0] = 0.15 + 0.05 * i if misleading else 0.6 - 0.04 * i
    return targets, np.clip(probabilities, 0, 1)


# Computed with the team's metrics.py (evaluate) on fixture_arrays().
TEAM_EXPECTED = {
    ("binary", "macro_f1"): 0.6190476190476191,
    ("binary", "roc_auc"): 0.7583333333333333,
    ("binary", "pr_auc_average_precision"): 0.8552669552669552,
    ("binary", "balanced_accuracy"): 0.6333333333333333,
    ("categories_on_true_misleading", "macro_f1_all_12"): 0.15833333333333333,
    ("categories_on_true_misleading", "micro_f1"): 0.1686746987951807,
    ("categories_on_true_misleading", "hit_at_1"): 0.1,
    ("categories_on_true_misleading", "hit_at_2_any_on_at_least_two_labels"): 0.25,
    ("categories_on_true_misleading", "macro_roc_auc_available_categories"): 0.4178240740740741,
    ("whole_pipeline", "hit_at_1"): 0.1,
    ("whole_pipeline", "micro_f1"): 0.14705882352941177,
    ("whole_pipeline", "subset_accuracy_exact_match"): 0.25,
}


@pytest.mark.parametrize(("part", "name"), list(TEAM_EXPECTED))
def test_team_metrics_match_the_team_implementation(part, name):
    targets, probabilities = fixture_arrays()
    result = team_metrics(targets, probabilities)
    assert result[part][name] == pytest.approx(TEAM_EXPECTED[(part, name)], abs=1e-12)


def test_team_confusion_matrix():
    targets, probabilities = fixture_arrays()
    assert team_metrics(targets, probabilities)["binary"]["confusion_matrix"] == [[4, 2], [4, 6]]


def test_threshold_and_recall_at_false_warning_rate_by_hand():
    # 10 clean charts at 0.0, 0.1, ..., 0.9; index ceil(0.9 * 10) = 9 -> 0.9,
    # so no clean chart is above the threshold (at most 10% allowed).
    y = np.array([0] * 10 + [1] * 4)
    p = np.array([i / 10 for i in range(10)] + [0.95, 0.9, 0.5, 0.99])
    assert threshold_at_fpr(y, p, 0.10) == pytest.approx(0.9)
    # Caught: 0.95 and 0.99 (0.9 is not above 0.9) -> 2 of 4.
    assert recall_at_fpr(y, p, 0.10) == pytest.approx(0.5)


def test_hit_at_k_by_hand():
    true = np.array([[1, 0, 0], [0, 0, 1], [0, 0, 0], [0, 1, 1]])
    scores = np.array([[0.9, 0.5, 0.1], [0.9, 0.5, 0.1], [0.9, 0.5, 0.1], [0.2, 0.1, 0.3]])
    # Clean row 2 is skipped. Top 1: right, wrong, right -> 2/3.
    assert hit_at_k(true, scores, 1) == pytest.approx(2 / 3)
    # Top 2 of row 1 is (0, 1): still wrong -> 2/3.
    assert hit_at_k(true, scores, 2) == pytest.approx(2 / 3)
    assert hit_at_k(np.zeros((2, 3)), scores[:2], 1) is None


def test_quick_and_report_have_the_main_numbers():
    targets, probabilities = fixture_arrays()
    quick = Evaluator.quick(targets, probabilities)
    assert quick["binary_macro_f1"] == pytest.approx(TEAM_EXPECTED[("binary", "macro_f1")])
    assert quick["roc_auc"] == pytest.approx(TEAM_EXPECTED[("binary", "roc_auc")])
    groups = np.arange(16) // 2
    report = Evaluator(bootstrap=50).report(targets, probabilities, groups, targets, probabilities)
    ours = report["ours"]
    assert ours["charts"] == 16 and ours["misleading"] == 10
    low, high = ours["ci95"]["caught_at_10pct_false_warnings"]
    assert 0 <= low <= ours["caught_at_10pct_false_warnings"] <= high <= 1
    assert set(report) == {"team", "ours", "at_validation_thresholds"}


def test_predictions_frame_round_trip():
    import pandas as pd

    targets, probabilities = fixture_arrays()
    frame = Evaluator().predictions_frame(pd.DataFrame({"key": [f"c{i}" for i in range(16)]}), targets, probabilities)
    back_targets, back_probabilities = Evaluator.arrays_from_frame(frame)
    np.testing.assert_array_equal(back_targets, targets)
    np.testing.assert_allclose(back_probabilities, probabilities)
