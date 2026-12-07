"""Which real charts train, validate and test: the split modes and a leak check.

Split modes (``SplitPlan.mode``):

============== ================================= ================ ==============
mode           training charts                    validation       test
============== ================================= ================ ==============
track1         526 (Misviz dev + val)             fold 0 of the    2,073 (Misviz
               = the paper's charts               526              test)
official       same as track1 (alias)
track2         2,077 (526 + 1,551 moved           fold 0 of the    522
               from the test)                     2,077
curve_1026     526 + 500 moved                    fold 0           510 (curve_test)
curve_1526     526 + 1,000 moved                  fold 0           510
curve_2077     track 2's 2,077                    fold 0           510
team_official  Misviz dev (131)                   Misviz val minus 2,073 (Misviz
                                                  real/validation/ test)
                                                  34
team_1708      the team's 1,708                   the team's 395   the team's 500
               (team_real_split.csv)
============== ================================= ================ ==============

Validation for the tracks and the curve = one grouped fold of the training
charts (``t1_fold`` / ``t2_fold``): near-duplicates stay in one fold, and
the test charts are never used to choose anything.

``SplitAudit`` counts the websites and near-duplicate groups that two parts
share. A shared group means a near-copy of a test chart was trained on.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from chart_check.training.config import write_json_atomic
from chart_check.training.data.sources import (
    TEAM_EXCLUDED_ID,
    ArrowChartStore,
    TeamIdMap,
    metadata_frame,
)

logger = logging.getLogger(__name__)

# misviz_index of real/validation/34, the chart the team excludes.
TEAM_EXCLUDED_MISVIZ_INDEX = 231

# For each mode: (Arrow split with the training charts, fold column, test split).
_TRACK_MODES = {
    "track1": ("track1_train", "t1_fold", "track1_test"),
    "official": ("track1_train", "t1_fold", "track1_test"),
    "track2": ("track2_train", "t2_fold", "track2_test"),
    "curve_1026": ("curve_train_1026", "t2_fold", "curve_test"),
    "curve_1526": ("curve_train_1526", "t2_fold", "curve_test"),
    "curve_2077": ("track2_train", "t2_fold", "curve_test"),
}
SPLIT_MODES = (*_TRACK_MODES, "team_official", "team_1708")


@dataclass
class SplitParts:
    """The three real parts of one split mode.

    Attributes:
        mode: The split mode.
        train: Real training charts (Arrow ``Dataset``).
        val: Real validation charts (checkpoint choice, early stopping).
        test: Real test charts (final score only).
        notes: Facts worth logging (charts missing, exclusions...).
    """

    mode: str
    train: Any
    val: Any
    test: Any
    notes: list[str] = field(default_factory=list)

    def sizes(self) -> dict[str, int]:
        """Charts per part."""
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}


class SplitPlan:
    """Resolve a split mode into train / validation / test Arrow datasets.

    Args:
        mode: One of ``SPLIT_MODES``.
        validation_fold: Fold of the training charts used for validation.
        team_split_csv: The team's CSV, for ``team_1708``.
    """

    def __init__(self, mode: str, validation_fold: int = 0, team_split_csv: str | Path | None = None) -> None:
        if mode not in SPLIT_MODES:
            raise ValueError(f"split must be one of {SPLIT_MODES}, got {mode!r}")
        self.mode = mode
        self.validation_fold = validation_fold
        self.team_split_csv = team_split_csv

    def resolve(self, store: ArrowChartStore, team_map: TeamIdMap | None = None) -> SplitParts:
        """Pick the charts of each part.

        Args:
            store: The Arrow datasets.
            team_map: Optional pre-built id map (``team_1708`` builds one).
        """
        if self.mode in _TRACK_MODES:
            return self._track(store)
        if self.mode == "team_official":
            return self._team_official(store)
        return self._team_1708(store, team_map)

    def _track(self, store: ArrowChartStore) -> SplitParts:
        """Tracks and learning curve: validation = one grouped fold."""
        base_name, fold_column, test_name = _TRACK_MODES[self.mode]
        base = store.real[base_name]
        # Read only the fold column: no picture is decoded here.
        folds = np.asarray(metadata_frame(base, [fold_column])[fold_column])
        is_val = folds == self.validation_fold
        if not is_val.any():
            raise ValueError(f"No chart in fold {self.validation_fold} of {base_name}")
        # Charts without a fold (-1: a handful in the curve splits) train.
        train = base.select(np.flatnonzero(~is_val).tolist())
        val = base.select(np.flatnonzero(is_val).tolist())
        notes = [f"validation = {fold_column} == {self.validation_fold} of {base_name}"]
        return SplitParts(self.mode, train, val, store.real[test_name], notes)

    def _team_official(self, store: ArrowChartStore) -> SplitParts:
        """Misviz's own splits: dev trains, val selects, test scores."""
        all_charts = store.real["all"]
        frame = metadata_frame(all_charts, ["misviz_index", "official"])
        excluded = frame.misviz_index == TEAM_EXCLUDED_MISVIZ_INDEX
        pick = {
            "train": frame.official == "dev",
            "val": (frame.official == "val") & ~excluded,
            "test": frame.official == "test",
        }
        parts = {name: all_charts.select(np.flatnonzero(mask.to_numpy()).tolist()) for name, mask in pick.items()}
        notes = [
            f"{TEAM_EXCLUDED_ID} (misviz {TEAM_EXCLUDED_MISVIZ_INDEX}) excluded from validation, as the team does",
            "misviz 1335 (val) and 4 test charts are not in the Arrow data: val 394 of 395, test 2,073 of 2,077",
        ]
        return SplitParts(self.mode, parts["train"], parts["val"], parts["test"], notes)

    def _team_1708(self, store: ArrowChartStore, team_map: TeamIdMap | None) -> SplitParts:
        """The team's saved split: their CSV mapped to our charts."""
        if not self.team_split_csv:
            raise ValueError("team_1708 needs team_split_csv")
        team_map = team_map or TeamIdMap.from_store(store)
        all_charts = store.real["all"]
        frame = metadata_frame(all_charts, ["misviz_index"])
        position = {int(m): i for i, m in enumerate(frame.misviz_index)}
        split = team_map.read_split_csv(self.team_split_csv, present=set(position))
        parts, notes = {}, []
        for role, name in (("train", "train"), ("validation", "val"), ("test", "test")):
            rows = split[split.split == role]
            missing = rows[~rows.in_arrow]
            if len(missing):
                notes.append(f"{role}: {len(missing)} of {len(rows)} charts not in the Arrow data: "
                             + ", ".join(missing.image_id))
            indices = [position[int(m)] for m in rows[rows.in_arrow].misviz_index]
            parts[name] = all_charts.select(sorted(indices))
        return SplitParts(self.mode, parts["train"], parts["val"], parts["test"], notes)


def balanced_subsample(dataset: Any, n: int, seed: int, label_column: str = "is_misleading") -> Any:
    """Pick about ``n`` charts, half misleading and half not (smoke runs).

    Args:
        dataset: Arrow dataset with an ``is_misleading`` column.
        n: Charts wanted (all charts if the dataset is smaller).
        seed: Random seed of the pick.
    """
    if len(dataset) <= n:
        return dataset
    labels = np.asarray(metadata_frame(dataset, [label_column])[label_column]).astype(int)
    rng = np.random.default_rng(seed)
    chosen = []
    # Half of each class, as far as the class has charts.
    for value in (1, 0):
        pool = rng.permutation(np.flatnonzero(labels == value))
        chosen.extend(pool[: n // 2].tolist())
    # Fill up from the rest when a class was too small.
    rest = rng.permutation(np.setdiff1d(np.arange(len(dataset)), chosen))
    chosen.extend(rest[: n - len(chosen)].tolist())
    return dataset.select(sorted(chosen))


class SplitAudit:
    """Leak check: what do the parts of a split share?

    For every pair of parts (train/val, train/test, val/test) it counts the
    shared chart keys (must be 0), near-duplicate groups and websites.
    Synthetic parts are compared by their data table (``table_id``).

    Args:
        parts: Part name -> Arrow dataset.
    """

    def __init__(self, parts: dict[str, Any]) -> None:
        self.parts = parts

    def run(self) -> dict[str, Any]:
        """Compute the audit.

        Returns:
            ``{"parts": {...counts...}, "pairs": {...}, "verdict": "ok" | "warning"}``.
        """
        frames = {}
        for name, data in self.parts.items():
            # Only the identifying columns that this dataset has.
            wanted = [c for c in ("key", "site", "group", "table_id", "is_misleading") if c in data.column_names]
            frames[name] = metadata_frame(data, wanted)
        report: dict[str, Any] = {"parts": {}, "pairs": {}}
        for name, frame in frames.items():
            report["parts"][name] = {
                "charts": len(frame),
                "misleading": int(frame.is_misleading.sum()) if "is_misleading" in frame else None,
                "websites": int(frame.site.nunique()) if "site" in frame else None,
                "near_duplicate_groups": int(frame.group.nunique()) if "group" in frame else None,
            }
        problems = []
        for first, second in combinations(frames, 2):
            a, b = frames[first], frames[second]
            pair: dict[str, Any] = {"shared_keys": len(set(a.key) & set(b.key))}
            if pair["shared_keys"]:
                problems.append(f"{first}/{second} share {pair['shared_keys']} charts")
            if "group" in a and "group" in b:
                shared = sorted(set(a.group) & set(b.group))
                pair["shared_groups"] = len(shared)
                pair["shared_group_examples"] = [int(g) for g in shared[:10]]
                pair[f"{second}_charts_in_shared_groups"] = int(b.group.isin(shared).sum())
                if shared and "test" in (first, second):
                    problems.append(f"{first}/{second} share {len(shared)} near-duplicate groups")
            if "site" in a and "site" in b:
                sites = set(a.site) & set(b.site)
                pair["shared_websites"] = len(sites)
                pair[f"{second}_charts_from_shared_websites"] = round(float(b.site.isin(sites).mean()), 3)
            if "table_id" in a and "table_id" in b:
                pair["shared_data_tables"] = len(set(a.table_id) & set(b.table_id))
            report["pairs"][f"{first}/{second}"] = pair
        report["problems"] = problems
        report["verdict"] = "ok" if not problems else "warning"
        return report

    def log(self, report: dict[str, Any]) -> None:
        """Write the audit's main lines to the log."""
        for name, counts in report["parts"].items():
            logger.info("audit %-12s %s", name, counts)
        for pair, values in report["pairs"].items():
            short = {k: v for k, v in values.items() if k != "shared_group_examples"}
            logger.info("audit %-22s %s", pair, short)
        for problem in report["problems"]:
            logger.warning("audit: %s", problem)

    def save(self, report: dict[str, Any], path: str | Path) -> None:
        """Write the audit as JSON (atomically)."""
        write_json_atomic(path, report)
