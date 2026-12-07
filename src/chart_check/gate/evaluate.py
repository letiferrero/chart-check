"""The gate's test report: false rejects, false accepts, ROC-AUC, confusion.

Two numbers matter for the app:
    false-reject rate on real charts: real charts the gate turns away
        (the visitor sees "this doesn't look like a chart" for a chart);
    false-accept rate per negative source: photos, documents, tables, text
        pages the gate lets through to the classifier.

Rates come with a 95 % Wilson interval: on a few hundred pictures, 0 errors
does not mean 0 %.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from chart_check.gate.dataset import write_text_atomically


def roc_auc(labels: Sequence[int] | np.ndarray, scores: Sequence[float] | np.ndarray) -> float:
    """Area under the ROC curve, with ties counted as half (Mann-Whitney U).

    Args:
        labels: 1 = chart, 0 = not a chart.
        scores: Higher = more chart-like.

    Returns:
        The AUC, or NaN when only one class is present.
    """
    labels = np.asarray(labels).astype(bool)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Average ranks: tied scores share the mean of the ranks they span.
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    start = 0
    while start < len(scores):
        end = start
        while end + 1 < len(scores) and sorted_scores[end + 1] == sorted_scores[start]:
            end += 1
        ranks[order[start:end + 1]] = (start + end) / 2 + 1
        start = end + 1
    # U = sum of positive ranks minus its minimum; AUC = U / (n_pos * n_neg).
    u = ranks[labels].sum() - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * n_neg))


def wilson_interval(errors: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval of a rate errors / total.

    Args:
        errors: Count of errors.
        total: Count of pictures.
        z: Normal quantile (1.96 for 95 %).

    Returns:
        (low, high); (0, 1) when total is 0.
    """
    if total == 0:
        return 0.0, 1.0
    rate = errors / total
    denominator = 1 + z**2 / total
    centre = (rate + z**2 / (2 * total)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / total + z**2 / (4 * total**2)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass
class SourceResult:
    """How one source fared at the threshold.

    Attributes:
        source: The source name.
        label: 1 = charts (errors are false rejects), 0 = others (false accepts).
        n: Pictures of the source in the split.
        errors: Rejected charts, or accepted non-charts.
        rate: errors / n.
        ci95: Wilson 95 % interval of the rate.
    """

    source: str
    label: int
    n: int
    errors: int
    rate: float
    ci95: tuple[float, float]

    @property
    def kind(self) -> str:
        """"false reject" for chart sources, "false accept" for the others."""
        return "false reject" if self.label == 1 else "false accept"


@dataclass
class GateReport:
    """Metrics of one gate (trained head or zero-shot) on one split.

    Attributes:
        name: E.g. "trained head" or "zero-shot".
        split: The split scored ("test" for the report).
        threshold: Scores >= threshold are accepted as charts.
        n: Pictures scored.
        roc_auc: Ranking quality, independent of the threshold.
        confusion: Counts of chart/other x accepted/rejected.
        per_source: One SourceResult per source.
        notes: Free-text remarks (sample size, fallbacks).
    """

    name: str
    split: str
    threshold: float
    n: int
    roc_auc: float
    confusion: dict[str, int]
    per_source: list[SourceResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @classmethod
    def compute(cls, name: str, labels: Sequence[int] | np.ndarray, scores: Sequence[float] | np.ndarray,
                sources: Sequence[str], threshold: float, split: str = "test") -> GateReport:
        """Score pictures against a threshold and summarise.

        Args:
            name: Name of the gate.
            labels: 1 = chart, 0 = not.
            scores: Chart scores in [0, 1].
            sources: Source name of each picture.
            threshold: Accept when score >= threshold.
            split: The split's name, for the report.

        Returns:
            The report.
        """
        labels = np.asarray(labels).astype(int)
        scores = np.asarray(scores, dtype=np.float64)
        sources = np.asarray(sources)
        accepted = scores >= threshold
        confusion = {
            "chart_accepted": int(((labels == 1) & accepted).sum()),
            "chart_rejected": int(((labels == 1) & ~accepted).sum()),
            "other_accepted": int(((labels == 0) & accepted).sum()),
            "other_rejected": int(((labels == 0) & ~accepted).sum()),
        }
        per_source = []
        # Charts first, then the negatives, each alphabetically.
        for source in sorted(set(sources.tolist()), key=lambda s: (-int(labels[sources == s][0]), s)):
            mask = sources == source
            label = int(labels[mask][0])
            # A chart source errs by rejecting, a negative source by accepting.
            errors = int((~accepted[mask]).sum() if label == 1 else accepted[mask].sum())
            n = int(mask.sum())
            per_source.append(SourceResult(source, label, n, errors, errors / n, wilson_interval(errors, n)))
        return cls(name=name, split=split, threshold=float(threshold), n=len(labels),
                   roc_auc=roc_auc(labels, scores), confusion=confusion, per_source=per_source)

    def rate(self, source: str) -> float:
        """Return the error rate of one source (KeyError when absent)."""
        for result in self.per_source:
            if result.source == source:
                return result.rate
        raise KeyError(source)

    @property
    def false_reject_rate(self) -> float:
        """Share of all charts rejected."""
        charts = self.confusion["chart_accepted"] + self.confusion["chart_rejected"]
        return self.confusion["chart_rejected"] / charts if charts else float("nan")

    @property
    def false_accept_rate(self) -> float:
        """Share of all non-charts accepted."""
        others = self.confusion["other_accepted"] + self.confusion["other_rejected"]
        return self.confusion["other_accepted"] / others if others else float("nan")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict, with the overall rates added."""
        data = asdict(self)
        data["false_reject_rate"] = self.false_reject_rate
        data["false_accept_rate"] = self.false_accept_rate
        return data

    def to_markdown(self) -> str:
        """Return the report as a Markdown section."""
        lines = [
            f"### {self.name} ({self.split}, {self.n} pictures)",
            "",
            f"Threshold {self.threshold:.4f} · ROC-AUC {self.roc_auc:.4f} · "
            f"false rejects {self.false_reject_rate:.2%} of charts · "
            f"false accepts {self.false_accept_rate:.2%} of non-charts",
            "",
            "| source | label | pictures | error | errors | rate | 95 % interval |",
            "|---|---|---:|---|---:|---:|---|",
        ]
        for result in self.per_source:
            low, high = result.ci95
            lines.append(
                f"| {result.source} | {'chart' if result.label else 'not a chart'} | {result.n} | "
                f"{result.kind} | {result.errors} | {result.rate:.2%} | {low:.1%} – {high:.1%} |"
            )
        c = self.confusion
        lines += [
            "",
            "| | accepted as chart | rejected |",
            "|---|---:|---:|",
            f"| chart | {c['chart_accepted']} | {c['chart_rejected']} |",
            f"| not a chart | {c['other_accepted']} | {c['other_rejected']} |",
        ]
        lines += [""] + [f"- {note}" for note in self.notes]
        return "\n".join(lines) + "\n"


def write_reports(reports: Sequence[GateReport], directory: str | Path, header: str = "") -> tuple[Path, Path]:
    """Write report.json and report.md (atomically) for several gates.

    Args:
        reports: One report per gate, e.g. trained head then zero-shot.
        directory: Where to write.
        header: Markdown text put before the tables.

    Returns:
        (json path, markdown path).
    """
    directory = Path(directory)
    json_path, markdown_path = directory / "report.json", directory / "report.md"
    write_text_atomically(json_path, json.dumps({report.name: report.to_dict() for report in reports}, indent=2))
    body = "# Chart gate report\n\n" + (header + "\n\n" if header else "")
    write_text_atomically(markdown_path, body + "\n".join(report.to_markdown() for report in reports))
    return json_path, markdown_path
