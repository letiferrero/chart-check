"""Turn a chart's list of issues into the 13 numbers a model learns.

Column 0 is ``is_misleading`` (1 when the chart has at least one issue),
columns 1-12 are the issues in the team's fixed ``ISSUE_LABELS`` order.
This is the order of every model output, prediction file and export.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from chart_check.preprocessing import ISSUE_LABELS

TARGET_NAMES = ["is_misleading", *ISSUE_LABELS]

# The Arrow datasets spell the issues exactly like ISSUE_LABELS. The mapping
# is written out anyway so a renamed issue fails loudly here instead of
# silently becoming "no issue".
ARROW_TO_ISSUE = {
    "3d": "3d",
    "discretized continuous variable": "discretized continuous variable",
    "dual axis": "dual axis",
    "inappropriate axis range": "inappropriate axis range",
    "inappropriate item order": "inappropriate item order",
    "inappropriate use of line chart": "inappropriate use of line chart",
    "inappropriate use of pie chart": "inappropriate use of pie chart",
    "inconsistent binning size": "inconsistent binning size",
    "inconsistent tick intervals": "inconsistent tick intervals",
    "inverted axis": "inverted axis",
    "misrepresentation": "misrepresentation",
    "truncated axis": "truncated axis",
}
assert sorted(ARROW_TO_ISSUE.values()) == sorted(ISSUE_LABELS), "issue mapping out of date"

# Which Arrow column holds each label version. Only real charts were
# curated: synthetic charts always use "misleader".
LABEL_COLUMNS = {"v1": "misleader", "v2": "misleader_v2", "v3": "misleader_v3"}


class TargetEncoder:
    """Encode issue lists as 13-column float targets.

    Args:
        label_version: ``v1`` (original), ``v2`` or ``v3`` (curated real
            training labels; test labels are identical in every version).

    Example:
        >>> TargetEncoder().encode(["3d", "dual axis"])[:4]
        array([1., 1., 0., 1.], dtype=float32)
    """

    def __init__(self, label_version: str = "v1") -> None:
        if label_version not in LABEL_COLUMNS:
            raise ValueError(f"label_version must be one of {sorted(LABEL_COLUMNS)}")
        self.label_version = label_version
        self.names = list(TARGET_NAMES)
        self._position = {issue: 1 + k for k, issue in enumerate(ISSUE_LABELS)}

    def column(self, is_synthetic: bool) -> str:
        """The Arrow column with the labels of this version.

        Args:
            is_synthetic: Synthetic charts only have the original labels.
        """
        return "misleader" if is_synthetic else LABEL_COLUMNS[self.label_version]

    def encode(self, issues: Iterable[str] | None) -> np.ndarray:
        """Encode one chart.

        Args:
            issues: Issue names as written in the Arrow ``misleader`` column
                (an empty list = a chart without annotated issue).

        Returns:
            ``float32`` array of shape ``(13,)``.

        Raises:
            ValueError: An issue name that is not one of the 12.
        """
        target = np.zeros(len(self.names), dtype=np.float32)
        for name in issues or []:
            if name not in ARROW_TO_ISSUE:
                raise ValueError(f"Unknown issue label {name!r}")
            target[self._position[ARROW_TO_ISSUE[name]]] = 1.0
        # A chart is misleading when it has at least one issue.
        target[0] = float(target[1:].any())
        return target

    def encode_many(self, rows: Sequence[Iterable[str] | None]) -> np.ndarray:
        """Encode many charts: returns ``(n, 13)`` float32."""
        if len(rows) == 0:
            return np.zeros((0, len(self.names)), dtype=np.float32)
        return np.stack([self.encode(issues) for issues in rows])
