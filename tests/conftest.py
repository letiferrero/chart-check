"""Shared fixtures for the training package tests.

``tiny_arrow`` writes a miniature copy of the Arrow data layout (see
``src/chart_check/training/data/sources.py``): ``real/`` with every split
of the real data, ``synth_13855/`` and ``synth_all/`` with the synthetic
splits. Same columns and label spellings as the real folders, 40 real and
48 synthetic charts of 48 x 48 pixels, so tests stay fast on a CPU.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from chart_check.preprocessing import ISSUE_LABELS

REAL_COUNTS = {"dev": 6, "val": 10, "test": 24}
TINY_COUNTS = {
    "real": {"all": 40, "track1_train": 16, "track1_test": 24, "track2_train": 32, "track2_test": 8,
             "curve_train_1026": 24, "curve_train_1526": 28, "curve_test": 8},
    "synth_13855": {"train": 24, "val": 8},
    "synth_all": {"train": 32, "train_small": 8, "val": 8, "dev": 8, "test": 8},
}
CHART_TYPES = ("bar", "line", "pie", "scatter")


def _picture(i: int, synthetic: bool):
    """A small coloured picture, different for every chart."""
    from PIL import Image

    array = np.full((48, 48, 3), 255, dtype=np.uint8)
    array[8 + i % 20: 30 + i % 10, 6:40, i % 3] = (37 * i) % 200
    if synthetic:
        array[:, :4] = 0  # a frame only the synthetic charts have
    return Image.fromarray(array)


def _issues(i: int) -> list[str]:
    """One or two issues for misleading charts, none for the others."""
    if i % 2 == 0:
        return []
    issues = [ISSUE_LABELS[(i * 5) % 12]]
    if i % 4 == 1:
        issues.append(ISSUE_LABELS[(i * 3 + 1) % 12])
    return sorted(set(issues))


def _real_dataset():
    """40 real charts with every column of data/arrow/real."""
    from datasets import Dataset, Features, Image, Sequence, Value

    rows = []
    officials = ["dev"] * REAL_COUNTS["dev"] + ["val"] * REAL_COUNTS["val"] + ["test"] * REAL_COUNTS["test"]
    for i, official in enumerate(officials):
        issues = _issues(i)
        in_track1_train = official != "test"
        # 16 of the 24 test charts move into track 2's training charts.
        in_track2_train = in_track1_train or i < 32
        rows.append({
            "image": _picture(i, False), "key": f"real_{i:03d}", "misviz_index": i, "official": official,
            "chart_type": CHART_TYPES[i % 4], "misleader": issues, "misleader_v2": issues,
            "misleader_v3": issues[:1], "is_misleading": int(bool(issues)), "site": f"site{i % 5}",
            # Pairs of charts share a near-duplicate group.
            "group": i // 2,
            "t1": "train" if in_track1_train else "test", "t2": "train" if in_track2_train else "test",
            "t1_fold": (i // 2) % 5 if in_track1_train else -1, "t2_fold": (i // 2) % 5 if in_track2_train else -1,
            "curve_train_1026": in_track1_train or 16 <= i < 24,
            "curve_train_1526": in_track1_train or 16 <= i < 28,
            "curve_test": i >= 32,
        })
    features = Features({
        "image": Image(), "key": Value("string"), "misviz_index": Value("int32"), "official": Value("string"),
        "chart_type": Value("string"), "misleader": Sequence(Value("string")),
        "misleader_v2": Sequence(Value("string")), "misleader_v3": Sequence(Value("string")),
        "is_misleading": Value("int8"), "site": Value("string"), "group": Value("int32"),
        "t1": Value("string"), "t2": Value("string"), "t1_fold": Value("int8"), "t2_fold": Value("int8"),
        "curve_train_1026": Value("bool"), "curve_train_1526": Value("bool"), "curve_test": Value("bool"),
    })
    return Dataset.from_list(rows, features=features)


def _synthetic_dataset(n: int, offset: int):
    """n synthetic charts with the columns of data/arrow/synth_*."""
    from datasets import Dataset, Features, Image, Sequence, Value

    rows = []
    for j in range(n):
        i = offset + j
        issues = _issues(i)
        rows.append({
            "image": _picture(i, True), "key": f"synth_{i:04d}", "misviz_index": i, "official": "train",
            "chart_type": CHART_TYPES[i % 4], "misleader": issues, "table_id": f"table{i // 3}",
            "is_misleading": int(bool(issues)), "in_sample": True, "in_synth_training": True,
        })
    features = Features({
        "image": Image(), "key": Value("string"), "misviz_index": Value("int32"), "official": Value("string"),
        "chart_type": Value("string"), "misleader": Sequence(Value("string")), "table_id": Value("string"),
        "is_misleading": Value("int8"), "in_sample": Value("bool"), "in_synth_training": Value("bool"),
    })
    return Dataset.from_list(rows, features=features)


def build_tiny_arrow(root: Path) -> Path:
    """Write the three miniature Arrow folders under ``root``."""
    from datasets import DatasetDict

    real = _real_dataset()
    frame = real.select_columns(["t1", "t2", "curve_train_1026", "curve_train_1526", "curve_test"]).to_pandas()

    def pick(mask) -> list[int]:
        return np.flatnonzero(np.asarray(mask)).tolist()

    DatasetDict({
        "all": real,
        "track1_train": real.select(pick(frame.t1 == "train")),
        "track1_test": real.select(pick(frame.t1 == "test")),
        "track2_train": real.select(pick(frame.t2 == "train")),
        "track2_test": real.select(pick(frame.t2 == "test")),
        "curve_train_1026": real.select(pick(frame.curve_train_1026)),
        "curve_train_1526": real.select(pick(frame.curve_train_1526)),
        "curve_test": real.select(pick(frame.curve_test)),
    }).save_to_disk(str(root / "real"))
    DatasetDict({"train": _synthetic_dataset(24, 1000), "val": _synthetic_dataset(8, 2000)}).save_to_disk(
        str(root / "synth_13855"))
    DatasetDict({
        "train": _synthetic_dataset(32, 1000), "train_small": _synthetic_dataset(8, 3000),
        "val": _synthetic_dataset(8, 2000), "dev": _synthetic_dataset(8, 4000), "test": _synthetic_dataset(8, 5000),
    }).save_to_disk(str(root / "synth_all"))
    return root


@pytest.fixture(scope="session")
def tiny_arrow(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Path of a miniature ``data/arrow`` folder (built once per test session)."""
    pytest.importorskip("datasets")
    return build_tiny_arrow(tmp_path_factory.mktemp("arrow"))
