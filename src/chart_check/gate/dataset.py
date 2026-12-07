"""Writes the gate's pictures and one manifest per source to a work folder.

Layout under the work folder (data/gate by default, ignored by Git):

    images/<source>/<id>.jpg        the pictures, RGB JPEG, long side <= 640 px
    manifest/<source>.jsonl         one line per picture: id, label, split, group, path
    manifest/<source>.source.json   what the source is (licence, origin, counts)

Every file is written to "<name>.part" first and then renamed, so an
interrupted run never leaves a half-written file behind; a source whose
manifest exists is not built again unless forced.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from chart_check.gate.sources import ImageSource, to_rgb

logger = logging.getLogger(__name__)

# Long side of the stored pictures. SigLIP sees 384 x 384, so 640 keeps
# enough detail for any later model while keeping 10,000 photos under 1 GB.
MAX_SIDE = 640
JPEG_QUALITY = 90


def write_atomically(target: Path, write: Callable[[Path], None]) -> None:
    """Run write(partial_path), then move the finished file to target.

    Args:
        target: The final path.
        write: Writes the content to the path it is given.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    try:
        write(partial)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    # replace() is atomic on one file system: readers see the old or the new file.
    partial.replace(target)


def write_text_atomically(target: Path, text: str) -> None:
    """Write a text file atomically (see write_atomically)."""
    write_atomically(target, lambda path: path.write_text(text, encoding="utf-8"))


def safe_name(identifier: str) -> str:
    """Turn an id into a file name (letters, digits, dot, dash and underscore only)."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", identifier)


@dataclass(frozen=True)
class ManifestRow:
    """One picture of the gate dataset, as written in a manifest.

    Attributes:
        id: Unique within the source.
        source: The source name.
        label: 1 = chart, 0 = not a chart.
        split: "train", "val" or "test".
        group: Pictures of one group share a split.
        path: The picture, relative to the work folder.
    """

    id: str
    source: str
    label: int
    split: str
    group: str
    path: str


class GateDataset:
    """The pictures and manifests of one gate work folder."""

    def __init__(self, root: str | Path) -> None:
        """Point at a work folder (created when something is written).

        Args:
            root: The work folder, e.g. data/gate.
        """
        self.root = Path(root)
        self.images_dir = self.root / "images"
        self.manifest_dir = self.root / "manifest"

    def manifest_path(self, source: str) -> Path:
        """Return the manifest file of a source."""
        return self.manifest_dir / f"{source}.jsonl"

    def has(self, source: str) -> bool:
        """Whether a source has been built already."""
        return self.manifest_path(source).exists()

    def sources(self) -> list[str]:
        """Return the names of the built sources, sorted."""
        return sorted(path.stem for path in self.manifest_dir.glob("*.jsonl"))

    def build(self, source: ImageSource, force: bool = False) -> list[ManifestRow]:
        """Write the pictures of a source and its manifest.

        Args:
            source: The source to read.
            force: Build again even when the manifest exists.

        Returns:
            The manifest rows.

        Raises:
            SourceUnavailable: From source.prepare(), when it cannot be read.
        """
        # prepare() first: a fallback may change the source's name.
        source.prepare()
        if self.has(source.name) and not force:
            logger.info("%s: already built (%s), skipping; use --force to rebuild",
                        source.name, self.manifest_path(source.name))
            return self.read([source.name])

        folder = self.images_dir / source.name
        rows: list[ManifestRow] = []
        for item in source.iter_images():
            path = folder / f"{safe_name(item.id)}.jpg"
            # A picture written by an interrupted run is complete (atomic): reuse it.
            if force or not path.exists():
                image = to_rgb(item.image)
                image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
                # Every source is stored as JPEG, so compression cannot tell them apart.
                write_atomically(path, lambda partial: image.save(partial, format="JPEG", quality=JPEG_QUALITY))
            rows.append(ManifestRow(item.id, item.source, item.label, item.split, item.group,
                                    str(path.relative_to(self.root))))
            if len(rows) % 250 == 0:
                logger.info("%s: %d pictures", source.name, len(rows))

        lines = "".join(json.dumps(asdict(row)) + "\n" for row in rows)
        write_text_atomically(self.manifest_path(source.name), lines)
        description = {**source.describe(), "counts": dict(Counter(row.split for row in rows))}
        write_text_atomically(self.manifest_dir / f"{source.name}.source.json", json.dumps(description, indent=2))
        logger.info("%s: %d pictures written (%s)", source.name, len(rows), description["counts"])
        return rows

    def read(self, sources: Iterable[str] | None = None) -> list[ManifestRow]:
        """Read the manifest rows of some or all built sources.

        Args:
            sources: Source names; None means every built source.

        Returns:
            The rows, source by source, in manifest order.

        Raises:
            FileNotFoundError: When a requested source has no manifest.
        """
        rows = []
        for name in (self.sources() if sources is None else sources):
            with self.manifest_path(name).open(encoding="utf-8") as file:
                rows.extend(ManifestRow(**json.loads(line)) for line in file if line.strip())
        return rows

    def descriptions(self) -> list[dict[str, Any]]:
        """Return each built source's description (licence, origin, counts)."""
        found = []
        for name in self.sources():
            path = self.manifest_dir / f"{name}.source.json"
            if path.exists():
                found.append(json.loads(path.read_text(encoding="utf-8")))
        return found

    def open_image(self, row: ManifestRow) -> Image.Image:
        """Open and decode the picture of a manifest row."""
        with Image.open(self.root / row.path) as image:
            return image.convert("RGB")
