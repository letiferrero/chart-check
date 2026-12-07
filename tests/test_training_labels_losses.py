"""Targets and the multi-task loss of the training package."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import numpy as np  # noqa: E402

from chart_check.preprocessing import ISSUE_LABELS  # noqa: E402
from chart_check.training.labels import TARGET_NAMES, TargetEncoder  # noqa: E402
from chart_check.training.losses import MultiTaskLoss  # noqa: E402


def test_target_names_follow_issue_labels():
    assert TARGET_NAMES[0] == "is_misleading"
    assert TARGET_NAMES[1:] == list(ISSUE_LABELS)


def test_encode_sets_binary_and_issue_columns():
    encoder = TargetEncoder("v1")
    clean = encoder.encode([])
    two = encoder.encode([ISSUE_LABELS[3], ISSUE_LABELS[0]])
    assert clean.dtype == np.float32 and clean.shape == (13,)
    assert clean.sum() == 0
    assert two[0] == 1 and two[1 + 0] == 1 and two[1 + 3] == 1 and two.sum() == 3


def test_unknown_issue_is_refused():
    with pytest.raises(ValueError):
        TargetEncoder("v1").encode(["not an issue"])


def test_label_version_picks_column_but_synthetic_keeps_v1():
    encoder = TargetEncoder("v3")
    assert encoder.column(is_synthetic=False) == "misleader_v3"
    assert encoder.column(is_synthetic=True) == "misleader"
    with pytest.raises(ValueError):
        TargetEncoder("v9")


def test_issue_loss_ignores_clean_charts():
    loss = MultiTaskLoss()
    targets = torch.zeros(2, 13)
    targets[1, 0] = 1
    targets[1, 5] = 1
    logits = torch.zeros(2, 13, requires_grad=True)
    total, parts = loss(logits, targets)
    total.backward()
    # Clean chart (row 0): only its binary logit gets a gradient.
    assert torch.all(logits.grad[0, 1:] == 0)
    assert logits.grad[0, 0] != 0
    assert torch.all(logits.grad[1] != 0)
    # BCE of logit 0 is log(2), for both parts.
    assert parts["binary"] == pytest.approx(np.log(2), abs=1e-6)
    assert parts["issues"] == pytest.approx(np.log(2), abs=1e-6)


def test_issue_loss_is_zero_without_misleading_charts():
    loss = MultiTaskLoss()
    logits = torch.randn(3, 13, requires_grad=True)
    total, parts = loss(logits, torch.zeros(3, 13))
    total.backward()  # still differentiable
    assert parts["issues"] == 0


def test_positive_weights_are_clipped_square_roots():
    targets = np.zeros((10, 13), dtype=np.float32)
    targets[:4, 0] = 1
    targets[:4, 1] = 1  # 4 positive of 4 misleading -> neg/pos = 0 -> clipped to 1
    targets[0, 2] = 1  # 1 of 4 -> sqrt(3)
    weights = MultiTaskLoss.positive_weights(targets).numpy()
    assert weights.shape == (12,)
    assert weights[0] == pytest.approx(1.0)
    assert weights[1] == pytest.approx(np.sqrt(3), rel=1e-5)
    assert weights[5] == pytest.approx(1.0)  # no positive at all -> weight 1
