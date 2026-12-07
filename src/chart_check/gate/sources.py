"""Where the chart gate's training pictures come from.

Every source yields pictures with one label: 1 = chart, 0 = not a chart. Each
picture also gets a split (train / val / test) decided by a hash of its
*group*, so the split is the same on every machine and run, and pictures that
belong together (near-duplicate real charts, the charts and the rendered table
of one synthetic data table) always land on the same side.

Positives (charts):
    MisvizRealCharts: real Misviz charts, only from the classifier's training split.
    MisvizSynthCharts: Misviz-synth charts (the balanced 13,855 sample).
    ChartQAImages: optional extra charts from ChartQA, training only.

Negatives (not charts):
    ImageNetPhotos: photos from ImageNet-1k, or Imagenette when ImageNet is gated.
    RvlCdipDocuments: scanned documents of RVL-CDIP classes that never hold charts.
    RenderedTables: the Misviz-synth data tables drawn as tables (same numbers, no chart).
    TextPages: pages of plain text, drawn with matplotlib.

Licences and terms are in each class's ``licence`` and in docs/gate.md.
"""

from __future__ import annotations

import abc
import hashlib
import io
import itertools
import json
import logging
import random
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image

logger = logging.getLogger(__name__)

CHART = 1
NOT_CHART = 0

SPLITS = ("train", "val", "test")
# 70 / 15 / 15: enough validation charts to set a 1 % false-reject threshold.
DEFAULT_FRACTIONS = (0.70, 0.15, 0.15)
# Changing the salt reshuffles every split: keep it fixed once a gate is published.
SPLIT_SALT = "chart-gate-v1"

UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


class SourceUnavailable(RuntimeError):
    """A source cannot be read here (gated, removed, missing files): it is skipped."""


def unit_hash(key: str, salt: str = SPLIT_SALT) -> float:
    """Map a key to a number in [0, 1), the same on every machine and every run.

    Args:
        key: Any identifier, e.g. a group or picture id.
        salt: Mixed into the hash so different uses give unrelated orders.

    Returns:
        A float in [0, 1).
    """
    # sha256 rather than hash(): Python's hash() changes between processes.
    digest = hashlib.sha256(f"{salt}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def assign_split(
    group: str,
    fractions: tuple[float, float, float] = DEFAULT_FRACTIONS,
    salt: str = SPLIT_SALT,
) -> str:
    """Return "train", "val" or "test" for a group, deterministically.

    Args:
        group: The group key. Every picture of a group gets the same split.
        fractions: The share of train, val and test; must add up to 1.
        salt: See unit_hash.

    Returns:
        One of SPLITS.

    Raises:
        ValueError: If the fractions are not three non-negative shares of 1.
    """
    if len(fractions) != len(SPLITS) or min(fractions) < 0 or abs(sum(fractions) - 1) > 1e-9:
        raise ValueError(f"fractions must be three non-negative shares adding up to 1: {fractions}")
    position = unit_hash(group, salt)
    # Walk the cumulative shares: [0, 0.70) train, [0.70, 0.85) val, rest test.
    cumulative = 0.0
    for split, fraction in zip(SPLITS, fractions):
        cumulative += fraction
        if position < cumulative:
            return split
    return SPLITS[-1]


def content_id(image: Image.Image, prefix: str) -> str:
    """Return a short id made from the pixels, so the same picture gets the same id.

    Args:
        image: A decoded PIL image.
        prefix: The source name, kept in front of the hash for readability.

    Returns:
        E.g. "chartqa-3f2a9c...", 16 hex characters after the prefix.
    """
    # Pixels and size together: two different pictures cannot share an id by chance.
    digest = hashlib.sha1(image.tobytes() + repr((image.size, image.mode)).encode()).hexdigest()
    return f"{prefix}-{digest[:16]}"


def to_rgb(image: Image.Image) -> Image.Image:
    """Composite transparency onto white and convert to RGB, exactly as serving does.

    Args:
        image: Any PIL image.

    Returns:
        An RGB image.
    """
    # Same steps as SiglipChartModel.predict: a transparent PNG becomes black
    # with a plain convert("RGB"), so the alpha channel is composited first.
    rgba = image.convert("RGBA")
    white = Image.new("RGBA", rgba.size, "white")
    return Image.alpha_composite(white, rgba).convert("RGB")


def trim_padding(image: Image.Image, tolerance: int = 12, margin: float = 0.02) -> Image.Image:
    """Remove near-white borders around a picture, keeping a small margin.

    The Arrow copies of Misviz are padded to white 448 x 448 squares. Uploads
    are not, so the padding is removed: otherwise the gate could learn "white
    bars above and below = chart" instead of what a chart looks like.

    Args:
        image: An RGB image.
        tolerance: How far from pure white a pixel may be and still count as
            border (JPEG compression leaves the padding slightly grey).
        margin: White margin kept around the content, as a share of its size.

    Returns:
        The cropped image, or the image itself when it is blank.
    """
    # Content = pixels clearly darker than white; getbbox() frames them.
    gray = image.convert("L")
    content = gray.point(lambda value: 255 if value < 255 - tolerance else 0)
    box = content.getbbox()
    if box is None:
        return image
    left, top, right, bottom = box
    pad = round(margin * max(right - left, bottom - top))
    width, height = image.size
    return image.crop((max(0, left - pad), max(0, top - pad), min(width, right + pad), min(height, bottom + pad)))


@dataclass(frozen=True)
class GateImage:
    """One picture for the gate, with its label and split.

    Attributes:
        id: Unique within the source; used as the file name.
        source: The name of the source it came from.
        label: CHART (1) or NOT_CHART (0).
        split: "train", "val" or "test".
        group: Pictures of one group always share a split.
        image: The decoded picture.
    """

    id: str
    source: str
    label: int
    split: str
    group: str
    image: Image.Image


class ImageSource(abc.ABC):
    """A source of pictures that all have the same label.

    Subclasses set the class attributes and implement records(). The order of
    records() must be fixed, so a limit picks the same pictures every time.

    Attributes:
        name: Short name, used for folders, manifests and reports.
        label: CHART or NOT_CHART for every picture of the source.
        licence: The licence or terms of use, copied into gate.json.
        origin: Where the pictures come from (a dataset id or a path).
        train_only: True for sources that must never be used for val/test.
    """

    name: str = ""
    label: int = NOT_CHART
    licence: str = ""
    origin: str = ""
    train_only: bool = False

    def __init__(self, limit: int | None = None) -> None:
        """Create the source.

        Args:
            limit: The most pictures to take; None means all of them.

        Raises:
            ValueError: If the limit is negative.
        """
        if limit is not None and limit < 0:
            raise ValueError(f"limit must be >= 0, got {limit}")
        self.limit = limit

    def prepare(self) -> None:
        """Check that the source can be read, before any picture is taken.

        A source may switch to a fallback here (and change its name and
        origin). The default does nothing.

        Raises:
            SourceUnavailable: If the source cannot be read at all.
        """

    @abc.abstractmethod
    def records(self) -> Iterator[tuple[str, str, Image.Image]]:
        """Yield (id, group, image) for every picture, in a fixed order."""

    def split_for(self, group: str) -> str:
        """Return the split of a group (always "train" for train-only sources).

        Args:
            group: The group key of a picture.

        Returns:
            One of SPLITS.
        """
        return "train" if self.train_only else assign_split(group)

    def iter_images(self, limit: int | None = None) -> Iterator[GateImage]:
        """Yield the source's pictures with their label and split.

        Args:
            limit: Overrides the source's own limit when given.

        Yields:
            GateImage objects, at most `limit` of them.
        """
        cap = self.limit if limit is None else limit
        stream = self.records()
        if cap is not None:
            stream = itertools.islice(stream, cap)
        for record_id, group, image in stream:
            yield GateImage(
                id=record_id,
                source=self.name,
                label=self.label,
                split=self.split_for(group),
                group=group,
                image=image,
            )

    def describe(self) -> dict[str, Any]:
        """Return what gate.json records about the source.

        Returns:
            A JSON-serialisable dict.
        """
        return {
            "name": self.name,
            "label": self.label,
            "licence": self.licence,
            "origin": self.origin,
            "train_only": self.train_only,
            "limit": self.limit,
        }


# ---------------------------------------------------------------- Misviz (Arrow)


class _ArrowCharts(ImageSource):
    """Charts from one split of the Chart Check Arrow datasets (load_from_disk)."""

    label = CHART
    folder = ""

    def __init__(self, data_root: str | Path, split: str, limit: int | None = None) -> None:
        """Create the source.

        Args:
            data_root: The folder that holds real/ and synth_13855/ (a local copy
                of gs://charts_project/data-chart-check/arrow).
            split: The split of the DatasetDict to read.
            limit: The most charts to take; None means all.
        """
        super().__init__(limit)
        self.data_root = Path(data_root)
        self.split = split
        # Folder names only: gate.json may be published, local paths are private.
        self.origin = f"Arrow {self.folder}/ [{split}]"

    def _dataset(self) -> Any:
        """Open the split, or raise SourceUnavailable when the folder is missing."""
        from datasets import load_from_disk

        path = self.data_root / self.folder
        if not path.exists():
            raise SourceUnavailable(
                f"{path} does not exist: copy gs://charts_project/data-chart-check/arrow/"
                f"{self.folder} there, or pass --data-root"
            )
        return load_from_disk(str(path))[self.split]

    def prepare(self) -> None:
        """Open the dataset once, so a missing folder is reported before building."""
        self._check(self._dataset())

    def _check(self, dataset: Any) -> None:
        """Refuse data the gate must not train on (overridden by the real charts)."""

    def _group(self, row: dict[str, Any]) -> str:
        """Return the group key of a row."""
        return row["key"]

    def records(self) -> Iterator[tuple[str, str, Image.Image]]:
        """Yield the charts in a fixed pseudo-random order, padding removed."""
        dataset = self._dataset()
        self._check(dataset)
        # Order by a hash of the key: a limit then takes a spread of charts
        # (every site, every chart type) rather than the first rows.
        keys = list(dataset["key"])
        order = sorted(range(len(keys)), key=lambda index: unit_hash(keys[index]))
        for index in order:
            row = dataset[index]
            yield row["key"], self._group(row), trim_padding(to_rgb(row["image"]))


class MisvizRealCharts(_ArrowCharts):
    """Real Misviz charts, only from the split the classifier trains on.

    The gate never sees the classifier's test charts: a split whose name says
    "test" (or "all") is refused, and for the track splits every row must be
    marked "train" in the track's column (t1 / t2). Near-duplicates share a
    `group` in the dataset, which becomes the gate's split group.
    """

    name = "misviz_real"
    folder = "real"
    licence = (
        "Misviz (UKP Lab, TU Darmstadt), annotations CC BY-SA 4.0. The chart images "
        "belong to their websites: academic use only, never redistribute."
    )

    def __init__(self, data_root: str | Path, split: str = "track2_train", limit: int | None = None) -> None:
        """Create the source.

        Args:
            data_root: See _ArrowCharts.
            split: The classifier's training split (track2_train for the
                track-2 models; use the split your classifier trained on).
            limit: The most charts to take; None means all.

        Raises:
            ValueError: If the split is a test split or "all".
        """
        if "test" in split or split == "all":
            raise ValueError(f"the gate trains only on the classifier's training charts, not on {split!r}")
        super().__init__(data_root, split, limit)

    def _check(self, dataset: Any) -> None:
        """Make sure no row of a track split is one of the track's test charts."""
        match = re.match(r"track(\d)_", self.split)
        if match:
            column = f"t{match.group(1)}"
            if column in dataset.column_names and set(dataset[column]) != {"train"}:
                raise ValueError(f"{self.split} holds rows that are not marked train in {column}")

    def _group(self, row: dict[str, Any]) -> str:
        """Near-duplicate group of the dataset (perceptual hash), so copies stay together."""
        return f"misviz_real-group-{row['group']}"


class MisvizSynthCharts(_ArrowCharts):
    """Synthetic Misviz-synth charts from the balanced 13,855 sample.

    The group is the data table the chart was drawn from, the same key the
    RenderedTables source uses: a table and its charts share a split.
    """

    name = "misviz_synth"
    folder = "synth_13855"
    licence = "Misviz-synth (UKP Lab, TU Darmstadt), CC BY-SA 4.0."

    def __init__(self, data_root: str | Path, split: str = "train", limit: int | None = None) -> None:
        """Create the source.

        Args:
            data_root: See _ArrowCharts.
            split: "train" or "val" of synth_13855.
            limit: The most charts to take; None means all.
        """
        super().__init__(data_root, split, limit)

    def _group(self, row: dict[str, Any]) -> str:
        """The data table id (shared with RenderedTables)."""
        return row["table_id"]


# ------------------------------------------------------------- Hugging Face Hub


def _hf_class_names(schema_metadata: dict[bytes, bytes] | None, column: str) -> list[str] | None:
    """Read a ClassLabel's names from the metadata `datasets` writes into parquet files.

    Args:
        schema_metadata: The arrow schema metadata of a parquet file.
        column: The label column.

    Returns:
        The class names, or None when the column has none (or no metadata).
    """
    try:
        info = json.loads((schema_metadata or {}).get(b"huggingface", b"{}")).get("info", {})
        features = info.get("features", {})
        # Older files store the features as a list of {"name": ..., ...}.
        if isinstance(features, list):
            features = {feature.get("name"): feature for feature in features}
        names = features.get(column, {}).get("names")
    except (ValueError, AttributeError):
        return None
    return list(names) if names else None


class HubParquet:
    """Random access to the row groups of a dataset's parquet files on the Hub.

    Reading row groups (pyarrow) instead of a `datasets` stream lets a source
    jump to random parts of a dataset: many datasets are sorted by class, so
    the first rows of a stream would all be one class.

    Access is checked by reading one file's footer over HTTP (HfFileSystem).
    Rows are read from whole parquet files downloaded into the Hugging Face
    cache (hf_hub_download, parallel transfer), one file at a time and only as
    many files as the limit needs: one range request per 100 MB row group was
    ten times slower. Free the disk afterwards with
    ``uv run hf cache rm dataset/<repo id>``.

    A token, when one is configured (``hf auth login`` or HF_TOKEN), is used
    automatically; it is never read, printed or stored here.
    """

    def __init__(self, repo: str, splits: tuple[str, ...] | None = None, seed: int = 0) -> None:
        """Point at a dataset.

        Args:
            repo: The dataset id, e.g. "ILSVRC/imagenet-1k".
            splits: Use only files whose name starts with "<split>-"; None = all.
            seed: Seed of the order in which files and row groups are read.
        """
        from huggingface_hub import HfFileSystem

        self.repo = repo
        self.splits = splits
        self.seed = seed
        self.fs = HfFileSystem()

    def files(self) -> list[str]:
        """Return the dataset's parquet files for the chosen splits, sorted.

        Raises:
            SourceUnavailable: When the repository cannot be listed or has no such files.
        """
        from huggingface_hub import HfApi

        try:
            names = HfApi().list_repo_files(self.repo, repo_type="dataset")
        except Exception as error:
            raise SourceUnavailable(f"{self.repo}: cannot list files ({type(error).__name__})") from error
        files = sorted(
            name for name in names
            if name.endswith(".parquet")
            and (self.splits is None or PurePosixPath(name).name.startswith(tuple(f"{split}-" for split in self.splits)))
        )
        if not files:
            raise SourceUnavailable(f"{self.repo}: no parquet files for splits {self.splits}")
        return [f"datasets/{self.repo}/{name}" for name in files]

    def open(self, path: str) -> Any:
        """Open one parquet file (reads its footer only).

        Raises:
            SourceUnavailable: When the file cannot be read (gated, missing...).
        """
        import pyarrow.parquet as pq

        try:
            return pq.ParquetFile(self.fs.open(path))
        except Exception as error:
            # Only the error's type and first line: never anything that could
            # hold credentials (Hub errors do not contain tokens anyway).
            first_line = str(error).splitlines()[0][:200] if str(error) else ""
            raise SourceUnavailable(f"{self.repo}: {type(error).__name__}: {first_line}") from error

    def local_file(self, path: str) -> Path:
        """Download one parquet file into the Hugging Face cache (once) and return it.

        Raises:
            SourceUnavailable: When the download fails.
        """
        from huggingface_hub import hf_hub_download

        filename = path.split(f"datasets/{self.repo}/", 1)[1]
        try:
            return Path(hf_hub_download(self.repo, filename, repo_type="dataset"))
        except Exception as error:
            raise SourceUnavailable(f"{self.repo}/{filename}: {type(error).__name__}") from error

    def class_names(self, column: str) -> list[str] | None:
        """Return the names of a ClassLabel column, read from the first file."""
        return _hf_class_names(self.open(self.files()[0]).schema_arrow.metadata, column)

    def rows(self, columns: list[str]) -> Iterator[dict[str, Any]]:
        """Yield rows, one random row group after another.

        Files are visited in a seeded random order, and the row groups of each
        file too. Rows inside a row group keep their order.

        Args:
            columns: The columns to download.

        Yields:
            Dicts {column: value}.
        """
        import pyarrow.parquet as pq

        rng = random.Random(self.seed)
        files = self.files()
        rng.shuffle(files)
        for path in files:
            parquet = pq.ParquetFile(self.local_file(path))
            groups = list(range(parquet.metadata.num_row_groups))
            rng.shuffle(groups)
            for group in groups:
                yield from parquet.read_row_group(group, columns=columns).to_pylist()


def decode_image(value: Any) -> Image.Image:
    """Decode an image cell of a `datasets` parquet file ({"bytes", "path"}).

    Raises:
        ValueError: When the cell holds no bytes.
    """
    data = value.get("bytes") if isinstance(value, dict) else value
    if not data:
        raise ValueError("image cell without bytes")
    image = Image.open(io.BytesIO(data))
    image.load()
    return image


class _HubImages(ImageSource):
    """Pictures read from random row groups of a Hugging Face dataset.

    When the dataset has a class column, at most an equal share of the limit
    is taken from each class, so a few classes cannot fill the whole limit.
    """

    image_column = "image"
    label_column: str | None = "label"

    def __init__(self, limit: int | None = None, seed: int = 0) -> None:
        """Create the source.

        Args:
            limit: The most pictures to take; None means all of them.
            seed: Seed of the row-group order.
        """
        super().__init__(limit)
        self.seed = seed
        self.hub: HubParquet | None = None
        self.class_names: list[str] | None = None
        self.kept_classes: set[str] | None = None  # None = every class
        # Take an equal share of the limit per class (off for 1,000 classes).
        self.balance_classes = True
        # Pictures taken per class, recorded in the source description.
        self.class_counts: dict[str, int] = {}

    def _connect(self, repo: str, splits: tuple[str, ...] | None) -> HubParquet:
        """Check that a dataset can be read and remember it.

        Raises:
            SourceUnavailable: When it cannot be read.
        """
        hub = HubParquet(repo, splits, self.seed)
        # Opening the first file reads its footer: a gated dataset fails here.
        self.class_names = _hf_class_names(hub.open(hub.files()[0]).schema_arrow.metadata, self.label_column or "")
        self.hub = hub
        self.origin = f"hf://datasets/{repo}" + (f" [{', '.join(splits)}]" if splits else "")
        return hub

    def _class_of(self, row: dict[str, Any]) -> str | None:
        """Return the class name of a row, or None when the source has no classes."""
        if not self.label_column:
            return None
        value = row.get(self.label_column)
        if isinstance(value, int) and self.class_names and 0 <= value < len(self.class_names):
            return self.class_names[value]
        return None if value is None else str(value)

    def _keep(self, name: str | None) -> bool:
        """Whether a row of this class is used (all, or only kept_classes)."""
        return self.kept_classes is None or (name or "").lower() in self.kept_classes

    def records(self) -> Iterator[tuple[str, str, Image.Image]]:
        """Yield each picture once, with an equal share per class when the limit is set."""
        if self.hub is None:
            self.prepare()
        assert self.hub is not None
        columns = [self.image_column] + ([self.label_column] if self.label_column else [])
        share = None
        if self.limit is not None and self.label_column and self.balance_classes:
            n_classes = len(self.kept_classes or self.class_names or []) or 1
            # ceil(limit / classes): every class can fill its share of the limit.
            share = -(-self.limit // n_classes)
        per_class: dict[str | None, int] = {}
        self.class_counts = {}
        seen: set[str] = set()
        for row in self.hub.rows(columns):
            name = self._class_of(row)
            if not self._keep(name):
                continue
            if share is not None and per_class.get(name, 0) >= share:
                continue
            try:
                image = decode_image(row[self.image_column])
            except (ValueError, OSError) as error:
                logger.warning("%s: skipping an unreadable picture (%s)", self.name, error)
                continue
            record_id = content_id(image, self.name)
            # Some datasets repeat a picture on several rows (one per question).
            if record_id in seen:
                continue
            seen.add(record_id)
            per_class[name] = per_class.get(name, 0) + 1
            if name is not None:
                self.class_counts[name] = per_class[name]
            yield record_id, record_id, to_rgb(image)

    def describe(self) -> dict[str, Any]:
        """See ImageSource.describe; adds the pictures taken per class."""
        description = super().describe()
        if self.class_counts and self.balance_classes:
            description["classes"] = dict(sorted(self.class_counts.items()))
        elif self.class_counts:
            description["classes_seen"] = len(self.class_counts)
        return description


class ChartQAImages(_HubImages):
    """Extra positive charts from ChartQA, for training only.

    ChartQA is GPL-3.0: the pictures are used to train the gate and are never
    redistributed (not in the image, not in a bucket). They never enter the
    gate's val/test splits, so the reported numbers are on Misviz only.
    """

    name = "chartqa"
    label = CHART
    train_only = True
    label_column = None
    licence = "ChartQA (Masry et al., 2022), GPL-3.0: training only, never redistributed."
    REPO = "HuggingFaceM4/ChartQA"

    def prepare(self) -> None:
        """Check that ChartQA's training files can be read."""
        self._connect(self.REPO, ("train",))


class ImageNetPhotos(_HubImages):
    """Photos from ImageNet-1k validation, or Imagenette when ImageNet is gated.

    ILSVRC/imagenet-1k is gated on Hugging Face: the account must accept the
    ImageNet terms (non-commercial research and education, no redistribution)
    and a token must be configured. Without access, and with
    fallback="imagenette", the source switches to Imagenette (10 easy ImageNet
    classes) and logs why.

    A few ImageNet classes can show a chart on a screen or a waveform; they are
    dropped, so the gate is never taught that a photographed chart is not a chart.
    """

    label = NOT_CHART
    REPO = "ILSVRC/imagenet-1k"
    SPLITS = ("validation",)
    FALLBACK_REPO = "Multimodal-Fatima/Imagenette_train"
    FALLBACK_SPLITS = ("train",)
    # First synonym of the ImageNet class names that are left out.
    EXCLUDED_CLASSES = frozenset({"web site", "screen", "monitor", "television", "oscilloscope"})

    def __init__(self, limit: int | None = None, fallback: str = "imagenette", seed: int = 0) -> None:
        """Create the source.

        Args:
            limit: The most photos to take.
            fallback: "imagenette" to fall back when ImageNet is not accessible,
                "none" to fail instead.
            seed: See _HubImages.

        Raises:
            ValueError: For an unknown fallback.
        """
        if fallback not in {"imagenette", "none"}:
            raise ValueError(f"fallback must be 'imagenette' or 'none', not {fallback!r}")
        super().__init__(limit, seed)
        self.fallback = fallback
        self.name = "imagenet"
        self.licence = (
            "ImageNet-1k (ILSVRC), gated: the Hugging Face account must accept the ImageNet "
            "terms of access (non-commercial research and education, no redistribution)."
        )
        self.fallback_reason: str | None = None
        self._excluded: set[str] = set()

    def prepare(self) -> None:
        """Use ImageNet when the account has access, else the Imagenette fallback.

        Raises:
            SourceUnavailable: When neither can be read (or fallback="none").
        """
        try:
            self._connect(self.REPO, self.SPLITS)
        except SourceUnavailable as error:
            if self.fallback == "none":
                raise
            self.fallback_reason = str(error)
            logger.warning(
                "ImageNet is not accessible (%s). Using the Imagenette fallback %s instead. "
                "To use ImageNet: accept the terms on https://huggingface.co/datasets/%s "
                "and log in (hf auth login) or set HF_TOKEN.",
                error, self.FALLBACK_REPO, self.REPO,
            )
            self._connect(self.FALLBACK_REPO, self.FALLBACK_SPLITS)
            self.name = "imagenette"
            self.licence = (
                "Imagenette (fast.ai, Apache-2.0), a 10-class subset of ImageNet; the photos "
                "keep ImageNet's non-commercial terms. No redistribution."
            )
            return
        if not self.class_names:
            logger.warning("ImageNet class names not found: no class is left out.")
        # 1,000 classes: an equal share per class would be < 10 photos each, and
        # ImageNet validation is already in random class order, so it is off.
        self.balance_classes = False
        # Names look like "web site, website, internet site, site".
        self._excluded = {
            name for name in (self.class_names or [])
            if name.split(",")[0].strip().lower() in self.EXCLUDED_CLASSES
        }

    def _keep(self, name: str | None) -> bool:
        """Drop the classes that may show a chart."""
        return name not in self._excluded

    def describe(self) -> dict[str, Any]:
        """See ImageSource.describe; adds why the fallback was used."""
        return {**super().describe(), "fallback_reason": self.fallback_reason}


class RvlCdipDocuments(_HubImages):
    """Scanned documents from RVL-CDIP, only classes that never hold a chart.

    RVL-CDIP has 16 classes. Presentations, scientific reports and
    publications, budgets, news articles and advertisements can contain
    charts, so they are left out. Grey-scale scans.

    The source is RVL-CDIP Mini (dvgodoy/rvl_cdip_mini): 4,000 documents,
    250 per class, in 100-row row groups, about 2,500 in the kept classes. The
    full RVL-CDIP mirrors on the Hub are sorted by class in 270 MB row groups
    (chainyo/rvl-cdip) or script-based (aharley/rvl_cdip, which `datasets`
    no longer runs), so sampling from them would download gigabytes.
    """

    name = "rvl_cdip"
    label = NOT_CHART
    label_column = "category"
    licence = (
        "RVL-CDIP (Harley et al., 2015) via RVL-CDIP Mini, from the IIT-CDIP / Legacy Tobacco "
        "Document Library collection: research use, no redistribution."
    )
    REPO = "dvgodoy/rvl_cdip_mini"
    KEPT_CLASSES = frozenset({
        "letter", "form", "email", "handwritten", "specification", "file folder",
        "invoice", "questionnaire", "resume", "memo",
    })

    def prepare(self) -> None:
        """Check that the documents can be read.

        Raises:
            SourceUnavailable: When they cannot (the source is then skipped).
        """
        self._connect(self.REPO, None)
        self.kept_classes = set(self.KEPT_CLASSES)


# ------------------------------------------------------------- rendered pictures


def table_files(tables_dir: str | Path) -> list[Path]:
    """Return the CSV data tables of Misviz-synth, one file per table id.

    The same table appears under several file names (one per chart family);
    the first in a fixed pseudo-random order is kept.

    Args:
        tables_dir: Folder of the CSV files (vis_output/data_tables).

    Returns:
        The kept files, in that fixed order.

    Raises:
        SourceUnavailable: When the folder does not exist.
    """
    folder = Path(tables_dir)
    if not folder.is_dir():
        raise SourceUnavailable(
            f"{folder} does not exist: it is Misviz-synth's vis_output/data_tables "
            "(gs://charts_project/data-chart-check/extracted/data/misviz_synth/vis_output/data_tables/)"
        )
    files = sorted(folder.glob("*.csv"), key=lambda path: unit_hash(path.name))
    kept, seen = [], set()
    for path in files:
        match = UUID.search(path.name)
        table_id = match.group(0) if match else path.stem
        if table_id not in seen:
            seen.add(table_id)
            kept.append(path)
    return kept


class RenderedTables(ImageSource):
    """Misviz-synth data tables drawn as tables: the same numbers, but no chart.

    These are the hardest in-domain negatives: rows, columns and numbers like
    a chart's data, without any marks. The look varies (fonts, sizes, grid
    lines, header colours, stripes, captions) so the gate cannot learn one style.
    """

    name = "tables"
    label = NOT_CHART
    licence = "Misviz-synth data tables (UKP Lab, TU Darmstadt), CC BY-SA 4.0; drawn here."

    def __init__(self, tables_dir: str | Path, limit: int | None = None) -> None:
        """Create the source.

        Args:
            tables_dir: Folder of the CSV data tables.
            limit: The most tables to draw.
        """
        super().__init__(limit)
        self.tables_dir = Path(tables_dir)
        self.origin = "Misviz-synth data_tables/ (CSV), drawn here"

    def prepare(self) -> None:
        """Check that the folder exists."""
        table_files(self.tables_dir)

    def records(self) -> Iterator[tuple[str, str, Image.Image]]:
        """Draw each table with a look chosen from its id."""
        from chart_check.gate.render import draw_table, read_table

        for path in table_files(self.tables_dir):
            match = UUID.search(path.name)
            table_id = match.group(0) if match else path.stem
            try:
                header, rows = read_table(path, seed=table_id)
            except (OSError, ValueError) as error:
                logger.warning("Skipping table %s: %s", path.name, error)
                continue
            # Group = the table id, as for MisvizSynthCharts: same split as its charts.
            yield f"table-{table_id}", table_id, draw_table(header, rows, seed=table_id)


class TextPages(ImageSource):
    """Pages of plain text (headings and paragraphs), drawn with matplotlib.

    Cheap negatives for "a document or a slide with only words". The words
    come from the data tables' headers and labels, so the vocabulary matches
    chart titles and the gate cannot use the words themselves.
    """

    name = "text_pages"
    label = NOT_CHART
    licence = "Drawn here; words from the Misviz-synth data tables (CC BY-SA 4.0)."

    def __init__(self, tables_dir: str | Path | None = None, limit: int | None = 200) -> None:
        """Create the source.

        Args:
            tables_dir: Folder of the CSV data tables for the vocabulary; None
                uses a small built-in vocabulary.
            limit: The number of pages to draw (it is generated, so never None).
        """
        super().__init__(200 if limit is None else limit)
        self.tables_dir = Path(tables_dir) if tables_dir else None
        self.origin = "generated; words from " + ("the Misviz-synth data tables" if self.tables_dir else "a built-in list")

    def records(self) -> Iterator[tuple[str, str, Image.Image]]:
        """Draw numbered pages, each with a look and text chosen from its number."""
        from chart_check.gate.render import draw_text_page, vocabulary

        words = vocabulary(self.tables_dir)
        for index in itertools.count():
            page_id = f"text-{index:05d}"
            yield page_id, page_id, draw_text_page(words, seed=page_id)
