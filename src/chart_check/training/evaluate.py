"""Metrics: the team's definitions and the project's user-facing ones.

The team's metrics (same definitions as their ``metrics.py``, so numbers
are comparable with their SigLIP reports), all at threshold 0.5:

- ``binary``: accuracy, balanced accuracy, macro-F1, precision / recall /
  F1 of the misleading class, ROC-AUC, average precision;
- ``categories_on_true_misleading``: the 12 issues on truly misleading
  charts: macro / micro F1, Hit@1, Hit@2-any (charts with 2 or more
  labels, and exactly 2), both-correct@2, recall@2;
- ``whole_pipeline``: issues shown only when the binary output also says
  "misleading" (what a user of the API sees).

The project's metrics (``ours``), which need no threshold from training:

- ``caught_at_10pct_false_warnings``: the threshold warns on 1 in 10 clean
  charts; the share of misleading charts above it;
- ``hit_at_2``: on misleading charts, one of the 2 top-scored issues is
  right;
- ``per_issue_average_precision``: how well each issue is ranked, on all
  charts (chance = the issue's share of charts).

With validation predictions, thresholds chosen on validation are applied
to the test charts and reported separately (``at_validation_thresholds``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from chart_check.preprocessing import ISSUE_LABELS
from chart_check.training.labels import TARGET_NAMES
from chart_check.training.runtime import autocast

# ---------------------------------------------------------------------------
# The team's metric definitions (ported from their recorded metrics.py)
# ---------------------------------------------------------------------------


def binary_metrics(targets: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    """Binary metrics at threshold 0.5 (team definition)."""
    predictions = probabilities >= 0.5
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=[0, 1], zero_division=0)
    # ROC-AUC and average precision need both classes.
    both = len(np.unique(targets)) == 2
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "macro_f1": float(f1.mean()),
        "positive_f1": float(f1[1]),
        "positive_precision": float(precision[1]),
        "positive_recall": float(recall[1]),
        "roc_auc": float(roc_auc_score(targets, probabilities)) if both else None,
        "pr_auc_average_precision": float(average_precision_score(targets, probabilities)) if both else None,
        "confusion_matrix": confusion_matrix(targets, predictions, labels=[0, 1]).tolist(),
        "per_class": [{"label": k, "precision": float(precision[k]), "recall": float(recall[k]),
                       "f1": float(f1[k]), "support": int(support[k])} for k in (0, 1)],
    }


def multilabel_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    classes: list[str],
    predictions: np.ndarray | None = None,
    binary_gate: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """The 12 issues (team definition).

    Rankings (Hit@k) use all 12 scores, so predicting many issues cannot
    inflate them. ``binary_gate`` (whole pipeline) counts a chart the binary
    output missed as a failure.

    Returns:
        The metrics, or ``None`` when there is no chart to score.
    """
    targets = np.asarray(targets, dtype=np.int8)
    if len(targets) == 0:
        return None
    if predictions is None:
        predictions = probabilities >= 0.5
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, average=None, zero_division=0)
    rows = []
    for k, label in enumerate(classes):
        available = len(np.unique(targets[:, k])) == 2
        rows.append({
            "category": label, "precision": float(precision[k]), "recall": float(recall[k]),
            "f1": float(f1[k]), "support": int(support[k]),
            "predicted_positives": int(predictions[:, k].sum()),
            "roc_auc": float(roc_auc_score(targets[:, k], probabilities[:, k])) if available else None,
            "average_precision": (float(average_precision_score(targets[:, k], probabilities[:, k]))
                                  if available else None),
        })
    counts = targets.sum(axis=1)
    positive = counts > 0
    # The 2 best-scored issues of every chart, and whether each is right.
    ranked = np.argsort(-probabilities, axis=1, kind="stable")[:, :2]
    ranked_truth = np.take_along_axis(targets, ranked, axis=1)
    gate = np.ones(len(targets), dtype=bool) if binary_gate is None else np.asarray(binary_gate, dtype=bool)

    def mean_on(values: np.ndarray, mask: np.ndarray) -> float | None:
        return float(np.mean(values[mask])) if mask.any() else None

    result = {
        "macro_f1_all_12": float(f1.mean()),
        "macro_precision_all_12": float(precision.mean()),
        "macro_recall_all_12": float(recall.mean()),
        "micro_f1": float(f1_score(targets, predictions, average="micro", zero_division=0)),
        "subset_accuracy_exact_match": float(accuracy_score(targets, predictions)),
        "per_label_accuracy": float(np.mean(targets == predictions)),
        "hit_at_1": mean_on((ranked_truth[:, 0] > 0) & gate, positive),
        "hit_at_1_on_single_label": mean_on((ranked_truth[:, 0] > 0) & gate, counts == 1),
        "hit_at_1_on_exactly_two_labels": mean_on((ranked_truth[:, 0] > 0) & gate, counts == 2),
        "hit_at_2_any_on_exactly_two_labels": mean_on((ranked_truth.sum(axis=1) > 0) & gate, counts == 2),
        "hit_at_2_any_on_at_least_two_labels": mean_on((ranked_truth.sum(axis=1) > 0) & gate, counts >= 2),
        "both_correct_at_2_on_exactly_two_labels": mean_on((ranked_truth.sum(axis=1) == 2) & gate, counts == 2),
        "recall_at_2_on_at_least_two_labels": mean_on(ranked_truth.sum(axis=1) / np.maximum(counts, 1) * gate,
                                                      counts >= 2),
        "misleading_images": int(positive.sum()),
        "images_with_at_least_two_labels": int((counts >= 2).sum()),
        "images_with_exactly_two_labels": int((counts == 2).sum()),
        "per_category": rows,
    }
    valid_auc = [r["roc_auc"] for r in rows if r["roc_auc"] is not None]
    result["macro_roc_auc_available_categories"] = float(np.mean(valid_auc)) if valid_auc else None
    result["roc_auc_categories_available"] = len(valid_auc)
    return result


def team_metrics(targets: np.ndarray, probabilities: np.ndarray,
                 classes: list[str] = ISSUE_LABELS) -> dict[str, Any]:
    """The team's ``evaluate``: binary, issues on true misleading, whole pipeline.

    Args:
        targets: ``(n, 13)``, binary first.
        probabilities: ``(n, 13)``, same layout.
    """
    binary = targets[:, 0].astype(int)
    categories = targets[:, 1:].astype(int)
    p_binary, p_categories = probabilities[:, 0], probabilities[:, 1:]
    positive = binary == 1
    # The API shows an issue only when the binary output is also >= 0.5.
    gated = (p_categories >= 0.5) & (p_binary[:, None] >= 0.5)
    return {
        "binary": binary_metrics(binary, p_binary),
        "categories_on_true_misleading": multilabel_metrics(
            categories[positive], p_categories[positive], classes),
        "whole_pipeline": multilabel_metrics(
            categories, p_categories * p_binary[:, None], classes,
            predictions=gated, binary_gate=p_binary >= 0.5),
    }


# ---------------------------------------------------------------------------
# The project's metrics (ported from the supervisor's reference)
# ---------------------------------------------------------------------------


def threshold_at_fpr(y: np.ndarray, p: np.ndarray, fpr: float) -> float:
    """The lowest threshold that warns on at most ``fpr`` of the clean charts."""
    clean = np.sort(p[y == 0])
    if len(clean) == 0:
        return 0.5
    return float(clean[min(len(clean) - 1, int(np.ceil((1 - fpr) * len(clean))))])


def recall_at_fpr(y: np.ndarray, p: np.ndarray, fpr: float) -> float:
    """Share of misleading charts caught when at most ``fpr`` of clean charts are warned."""
    if not (y == 1).any():
        return 0.0
    return float((p[y == 1] > threshold_at_fpr(y, p, fpr)).mean())


def hit_at_k(true_issues: np.ndarray, issue_scores: np.ndarray, k: int) -> float | None:
    """On charts with at least one issue: is one of the ``k`` top-scored issues right?"""
    rows = true_issues.sum(axis=1) > 0
    if not rows.any():
        return None
    top = np.argsort(-issue_scores[rows], axis=1, kind="stable")[:, :k]
    return float(np.take_along_axis(true_issues[rows], top, axis=1).any(axis=1).mean())


def best_f1_threshold(y: np.ndarray, p: np.ndarray, macro: bool = False) -> float:
    """The threshold with the best F1 (macro-F1 for the binary output) on these charts."""
    if y.sum() == 0 or y.sum() == len(y):
        return 0.5
    grid = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99)))

    def score(t: float) -> float:
        if macro:
            return f1_score(y, p >= t, average="macro", zero_division=0)
        return f1_score(y, p >= t, zero_division=0)

    return float(max(grid, key=score))


def group_bootstrap_ci(values_fn: Any, groups: np.ndarray, n: int = 300, seed: int = 42) -> list[float] | None:
    """95% interval of a metric, resampling near-duplicate groups (kept whole).

    Args:
        values_fn: ``indices -> metric value`` (may return ``None``).
        groups: Group id of every chart.
        n: Resamples.
        seed: Random seed.
    """
    rng = np.random.default_rng(seed)
    members = list(pd.Series(np.arange(len(groups))).groupby(groups).indices.values())
    values = []
    for _ in range(n):
        picked = rng.integers(0, len(members), len(members))
        value = values_fn(np.concatenate([members[j] for j in picked]))
        if value is not None:
            values.append(value)
    if not values:
        return None
    low, high = np.percentile(values, [2.5, 97.5])
    return [float(low), float(high)]


class Evaluator:
    """Predict with a model and score the predictions.

    Args:
        bootstrap: Resamples for the 95% intervals (0 = none).
        seed: Seed of the resampling.
    """

    def __init__(self, bootstrap: int = 300, seed: int = 42) -> None:
        self.bootstrap = bootstrap
        self.seed = seed
        self.names = list(TARGET_NAMES)

    @staticmethod
    def predict(model: torch.nn.Module, loader: Any, device: str, precision: str = "fp32") -> np.ndarray:
        """Probabilities ``(n, 13)`` for every chart of the loader, in order."""
        model.eval()
        chunks = []
        with torch.inference_mode():
            for inputs, _ in loader:
                with autocast(device, precision):
                    logits = model(inputs.to(device, non_blocking=True))
                chunks.append(torch.sigmoid(logits.float()).cpu().numpy())
        return np.concatenate(chunks) if chunks else np.zeros((0, len(TARGET_NAMES)), np.float32)

    @staticmethod
    def quick(targets: np.ndarray, probabilities: np.ndarray) -> dict[str, float | None]:
        """The few numbers checked after every epoch.

        ``binary_macro_f1`` (threshold 0.5) picks the best epoch, as in the
        team's runs; the others are logged.
        """
        y, p = targets[:, 0].astype(int), probabilities[:, 0]
        both = len(np.unique(y)) == 2
        positive = y == 1
        categories = None
        if positive.any():
            categories = float(f1_score(targets[positive, 1:].astype(int), probabilities[positive, 1:] >= 0.5,
                                        average="macro", zero_division=0))
        return {
            "binary_macro_f1": float(f1_score(y, p >= 0.5, average="macro", labels=[0, 1], zero_division=0)),
            "category_macro_f1": categories,
            "roc_auc": float(roc_auc_score(y, p)) if both else None,
            "caught_at_10pct": recall_at_fpr(y, p, 0.10) if both else None,
            "hit_at_2": hit_at_k(targets[:, 1:].astype(int), probabilities[:, 1:], 2),
        }

    def ours(self, targets: np.ndarray, probabilities: np.ndarray, groups: np.ndarray | None = None) -> dict[str, Any]:
        """The project's metrics (no threshold learned from training)."""
        y, p = targets[:, 0].astype(int), probabilities[:, 0]
        true, scores = targets[:, 1:].astype(int), probabilities[:, 1:]
        both = len(np.unique(y)) == 2
        per_issue = {}
        for k, issue in enumerate(ISSUE_LABELS):
            present = true[:, k].sum() > 0
            per_issue[issue] = {
                "support": int(true[:, k].sum()),
                "chance": float(true[:, k].mean()) if len(true) else None,
                "average_precision": float(average_precision_score(true[:, k], scores[:, k])) if present else None,
            }
        available = [v["average_precision"] for v in per_issue.values() if v["average_precision"] is not None]
        result: dict[str, Any] = {
            "charts": int(len(y)),
            "misleading": int(y.sum()),
            "caught_at_10pct_false_warnings": recall_at_fpr(y, p, 0.10) if both else None,
            "threshold_at_10pct_false_warnings": threshold_at_fpr(y, p, 0.10) if both else None,
            "hit_at_1": hit_at_k(true, scores, 1),
            "hit_at_2": hit_at_k(true, scores, 2),
            "macro_average_precision": float(np.mean(available)) if available else None,
            "per_issue_average_precision": per_issue,
        }
        if groups is not None and self.bootstrap and both:
            # Intervals: resample near-duplicate groups, not single charts.
            result["ci95"] = {
                "caught_at_10pct_false_warnings": group_bootstrap_ci(
                    lambda i: recall_at_fpr(y[i], p[i], 0.10), groups, self.bootstrap, self.seed),
                "hit_at_2": group_bootstrap_ci(
                    lambda i: hit_at_k(true[i], scores[i], 2), groups, self.bootstrap, self.seed),
            }
        return result

    @staticmethod
    def at_validation_thresholds(val_targets: np.ndarray, val_probabilities: np.ndarray,
                                 targets: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
        """Test metrics with thresholds chosen on the validation charts.

        Three choices, all made on validation only:
        the binary threshold with the best macro-F1, the threshold that warns
        on 10% of clean validation charts, and one F1-best threshold per issue.
        """
        vy, vp = val_targets[:, 0].astype(int), val_probabilities[:, 0]
        y, p = targets[:, 0].astype(int), probabilities[:, 0]
        binary_t = best_f1_threshold(vy, vp, macro=True)
        warn_t = threshold_at_fpr(vy, vp, 0.10)
        issue_t = [best_f1_threshold(val_targets[:, 1 + k].astype(int), val_probabilities[:, 1 + k])
                   for k in range(len(ISSUE_LABELS))]
        positive = y == 1
        issue_f1 = None
        if positive.any():
            predicted = probabilities[positive, 1:] >= np.asarray(issue_t)[None, :]
            issue_f1 = float(f1_score(targets[positive, 1:].astype(int), predicted, average="macro", zero_division=0))
        return {
            "binary_threshold": binary_t,
            "binary_macro_f1": float(f1_score(y, p >= binary_t, average="macro", labels=[0, 1], zero_division=0)),
            "warning_threshold_10pct_on_validation": warn_t,
            "caught_at_that_threshold": float((p[positive] > warn_t).mean()) if positive.any() else None,
            "false_warning_rate_at_that_threshold": float((p[~positive] > warn_t).mean()) if (~positive).any() else None,
            "issue_thresholds": dict(zip(ISSUE_LABELS, issue_t, strict=True)),
            "issue_macro_f1_on_true_misleading": issue_f1,
        }

    def report(
        self,
        targets: np.ndarray,
        probabilities: np.ndarray,
        groups: np.ndarray | None = None,
        val_targets: np.ndarray | None = None,
        val_probabilities: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Every metric of one set of charts.

        Args:
            targets, probabilities: ``(n, 13)`` arrays.
            groups: Near-duplicate group of every chart (for intervals).
            val_targets, val_probabilities: Validation arrays, to report
                test metrics at thresholds chosen on validation.
        """
        result = {"team": team_metrics(targets, probabilities), "ours": self.ours(targets, probabilities, groups)}
        if val_targets is not None and val_probabilities is not None:
            result["at_validation_thresholds"] = self.at_validation_thresholds(
                val_targets, val_probabilities, targets, probabilities)
        return result

    def predictions_frame(self, metadata: pd.DataFrame, targets: np.ndarray, probabilities: np.ndarray) -> pd.DataFrame:
        """One row per chart: ids, the 13 targets (``y_*``) and probabilities (``p_*``)."""
        frame = metadata.reset_index(drop=True).copy()
        for k, name in enumerate(self.names):
            frame[f"y_{name}"] = targets[:, k].astype(np.int8)
        for k, name in enumerate(self.names):
            frame[f"p_{name}"] = probabilities[:, k].astype(np.float32)
        return frame

    @staticmethod
    def arrays_from_frame(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Targets and probabilities back from a predictions frame."""
        targets = frame[[f"y_{n}" for n in TARGET_NAMES]].to_numpy(np.float32)
        probabilities = frame[[f"p_{n}" for n in TARGET_NAMES]].to_numpy(np.float32)
        return targets, probabilities
