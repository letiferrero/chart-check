"""Where the charts come from: the Arrow datasets and the team's chart ids.

``ArrowChartStore`` opens the three Hugging Face ``save_to_disk`` folders
(``real/``, ``synth_13855/``, ``synth_all/``) lazily: a folder is read only
when a split needs it. Pictures stay inside the Arrow files, so nothing is
unpacked.

``TeamIdMap`` translates the team's ids (``real/<hf_split>/<row>``, the row
inside the Hugging Face ``UKPLab/misviz`` split) into our ``misviz_index``
(the position in ``misviz.json``).

The mapping rule: row ``i`` of Hugging Face split ``s`` is the ``i``-th entry
of ``misviz.json`` whose ``split`` is ``s`` (``train`` = ``dev``,
``validation`` = ``val``, ``test`` = ``test``), i.e. the ``i``-th smallest
``misviz_index`` of that split. Checked on 2026-12-04:

- ``real/validation/34`` and ``real/test/147`` (the identical pair the team
  removed) map to misviz 231 and 181, whose file names carry the same
  content hash (``afe0b532608f683e``);
- the four charts the team showed as ``real/test/276``, ``754``, ``1144``
  and ``1178`` map to the same pictures and labels in our Arrow data.

Five Misviz charts could not be downloaded for the Arrow data
(``KNOWN_MISSING``). They keep their place in the order, so the rows after
them are not shifted.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# Charts per split in the Arrow folders (see data/arrow/README.md).
EXPECTED_COUNTS = {
    "real": {
        "all": 2599, "track1_train": 526, "track1_test": 2073,
        "track2_train": 2077, "track2_test": 522,
        "curve_train_1026": 1026, "curve_train_1526": 1526, "curve_test": 510,
    },
    "synth_13855": {"train": 11997, "val": 1858},
    "synth_all": {"train": 46164, "train_small": 5522, "val": 1858, "dev": 1778, "test": 2343},
}

# Hugging Face split name -> Misviz official split name.
HF_TO_OFFICIAL = {"train": "dev", "validation": "val", "test": "test"}
OFFICIAL_TO_HF = {v: k for k, v in HF_TO_OFFICIAL.items()}
# Rows per Hugging Face split in UKPLab/misviz.
MISVIZ_COUNTS = {"dev": 131, "val": 396, "test": 2077}
# Misviz charts missing from our Arrow data (download failed), with their split.
KNOWN_MISSING = {1335: "val", 1360: "test", 2010: "test", 2124: "test", 2536: "test"}
# The validation chart the team excludes (identical to real/test/147).
TEAM_EXCLUDED_ID = "real/validation/34"

_ID_PATTERN = re.compile(r"^real/(train|validation|test)/(\d+)$")


class ArrowChartStore:
    """Lazy access to the Arrow chart datasets.

    Args:
        data_root: Folder holding ``real/``, ``synth_13855/`` and
            ``synth_all/`` (a local copy, or the gcsfuse mount
            ``~/charts_project/data-chart-check/arrow``).

    Example:
        >>> store = ArrowChartStore("data/arrow")
        >>> store.real["track2_train"]   # doctest: +SKIP
    """

    def __init__(self, data_root: str | Path) -> None:
        self.data_root = Path(data_root).expanduser()
        self._cache: dict[str, Any] = {}

    def _load(self, folder: str) -> Any:
        """Open one ``save_to_disk`` folder once and keep it."""
        if folder not in self._cache:
            from datasets import load_from_disk

            path = self.data_root / folder
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} not found. Copy the Arrow data first "
                    "(scripts/workbench/sync_data.sh) or pass --data-root."
                )
            logger.info("Opening %s", path)
            self._cache[folder] = load_from_disk(str(path))
        return self._cache[folder]

    @property
    def real(self) -> Any:
        """The real charts: ``DatasetDict`` with every split ready."""
        return self._load("real")

    @property
    def synth_sample(self) -> Any:
        """The balanced synthetic sample (train 11,997 / val 1,858)."""
        return self._load("synth_13855")

    @property
    def synth_all(self) -> Any:
        """All of Misviz-synth with its own splits."""
        return self._load("synth_all")

    def available(self) -> list[str]:
        """The Arrow folders present under ``data_root``."""
        return [name for name in EXPECTED_COUNTS if (self.data_root / name).exists()]

    def check(self, expected: Mapping[str, Mapping[str, int]] = EXPECTED_COUNTS) -> dict[str, Any]:
        """Count the charts of every split and compare with the expected counts.

        Returns:
            ``{"counts": ..., "problems": [...]}``; an empty problem list
            means every present folder has the expected splits and sizes.
        """
        counts: dict[str, dict[str, int]] = {}
        problems: list[str] = []
        for folder in self.available():
            data = self._load(folder)
            counts[folder] = {split: len(data[split]) for split in data}
            for split, n in expected.get(folder, {}).items():
                if counts[folder].get(split) != n:
                    problems.append(f"{folder}/{split}: expected {n}, found {counts[folder].get(split)}")
        missing = sorted(set(expected) - set(counts))
        return {"data_root": str(self.data_root), "counts": counts,
                "missing_folders": missing, "problems": problems}


def metadata_frame(dataset: Any, columns: list[str] | None = None) -> pd.DataFrame:
    """The non-image columns of an Arrow dataset as a DataFrame (no decoding).

    Args:
        dataset: A Hugging Face ``Dataset``.
        columns: Columns to keep (default: every column except ``image``).
    """
    names = [c for c in dataset.column_names if c != "image"] if columns is None else columns
    return dataset.select_columns(names).to_pandas()


class TeamIdMap:
    """Translate the team's chart ids to ``misviz_index`` and back.

    Args:
        official_by_index: ``misviz_index -> official split`` for every
            Misviz chart (``dev``/``val``/``test``), including charts that
            are not in the Arrow data.
        expected_counts: Charts per official split (default: Misviz's
            131 / 396 / 2,077). Checked, so a wrong order cannot go unseen.
    """

    def __init__(
        self,
        official_by_index: Mapping[int, str],
        expected_counts: Mapping[str, int] = MISVIZ_COUNTS,
    ) -> None:
        # Step 1: list the misviz indices of each split in file order.
        self.order: dict[str, list[int]] = {split: [] for split in HF_TO_OFFICIAL.values()}
        for index in sorted(official_by_index):
            self.order[official_by_index[index]].append(int(index))
        # Step 2: the order must cover exactly the Hugging Face row counts.
        counts = {split: len(rows) for split, rows in self.order.items()}
        if counts != dict(expected_counts):
            raise ValueError(f"Split sizes {counts} differ from the expected {dict(expected_counts)}")
        # Step 3: the reverse lookup, misviz_index -> team id.
        self._to_id = {
            index: f"real/{OFFICIAL_TO_HF[split]}/{row}"
            for split, rows in self.order.items()
            for row, index in enumerate(rows)
        }

    @classmethod
    def from_store(
        cls,
        store: ArrowChartStore,
        known_missing: Mapping[int, str] = KNOWN_MISSING,
        expected_counts: Mapping[str, int] = MISVIZ_COUNTS,
    ) -> TeamIdMap:
        """Build the map from the Arrow ``real/all`` split + the missing charts."""
        frame = metadata_frame(store.real["all"], ["misviz_index", "official"])
        official = dict(zip(frame.misviz_index.astype(int), frame.official))
        for index, split in known_missing.items():
            # A chart can only be "missing" if the Arrow data really lacks it.
            if index in official:
                raise ValueError(f"misviz_index {index} is listed as missing but is present")
            official[index] = split
        return cls(official, expected_counts)

    @classmethod
    def from_misviz_json(cls, path: str | Path) -> TeamIdMap:
        """Build the map from ``misviz.json`` (the dataset's own file)."""
        entries = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls({i: entry["split"] for i, entry in enumerate(entries)})

    def to_misviz_index(self, image_id: str) -> int:
        """``real/test/125`` -> its ``misviz_index``.

        Raises:
            ValueError: The id is malformed or out of range.
        """
        match = _ID_PATTERN.match(image_id)
        if not match:
            raise ValueError(f"Not a team id (real/<train|validation|test>/<row>): {image_id!r}")
        rows = self.order[HF_TO_OFFICIAL[match.group(1)]]
        row = int(match.group(2))
        if row >= len(rows):
            raise ValueError(f"{image_id}: row {row} out of range ({len(rows)} rows)")
        return rows[row]

    def to_image_id(self, misviz_index: int) -> str:
        """``misviz_index`` -> the team's id."""
        return self._to_id[int(misviz_index)]

    def read_split_csv(self, path: str | Path, present: set[int] | None = None) -> pd.DataFrame:
        """Read and check the team's ``team_real_split.csv``.

        The same checks as the team's ``read_split``: columns ``image_id``
        and ``split``, unique ids, roles train / validation / test, and the
        excluded validation chart never used.

        Args:
            path: The CSV (``protocol/team_real_split.csv``).
            present: ``misviz_index`` values available in the Arrow data;
                charts outside it are flagged ``in_arrow = False``.

        Returns:
            One row per usable chart: ``image_id``, ``split``,
            ``misviz_index``, ``in_arrow``.
        """
        frame = pd.read_csv(path, dtype=str)
        if not {"image_id", "split"} <= set(frame.columns):
            raise ValueError(f"{path}: needs the columns image_id,split")
        frame = frame[["image_id", "split"]].copy()
        if not frame.image_id.is_unique:
            raise ValueError(f"{path}: duplicated image ids")
        if not set(frame.split) <= {"train", "validation", "test"}:
            raise ValueError(f"{path}: split must be train, validation or test")
        # The excluded chart may only appear as validation, and is dropped.
        excluded = frame.image_id == TEAM_EXCLUDED_ID
        if (excluded & (frame.split != "validation")).any():
            raise ValueError(f"{TEAM_EXCLUDED_ID} moved out of validation")
        frame = frame.loc[~excluded].reset_index(drop=True)
        frame["misviz_index"] = [self.to_misviz_index(i) for i in frame.image_id]
        frame["in_arrow"] = True if present is None else frame.misviz_index.isin(present)
        return frame
