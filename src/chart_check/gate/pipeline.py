"""The four steps of the chart gate: build -> embed -> fit -> evaluate.

Everything lives in one work folder (data/gate by default, ignored by Git):

    images/, manifest/      build: the pictures and their labels and splits
    embeddings/             embed: SigLIP vectors, resumable
    gate/gate.npz, .json    fit: the trained head (the file the API loads)
    zero_shot.npz           fit: the zero-shot baseline, for comparison
    report.json, report.md  evaluate: the test numbers of both
"""

from __future__ import annotations

import json
import logging
import platform
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from chart_check.gate.dataset import GateDataset, ManifestRow
from chart_check.gate.embed import EmbeddingCache, FrozenSiglipEmbedder
from chart_check.gate.evaluate import GateReport, write_reports
from chart_check.gate.model import (
    DEFAULT_TARGET_FRR,
    GATE_FILE,
    ChartGate,
    ZeroShotGate,
    threshold_for_false_reject_rate,
)
from chart_check.gate.sources import ImageSource, SourceUnavailable

logger = logging.getLogger(__name__)

# The chart source the threshold and the headline number are about.
REAL_SOURCE = "misviz_real"


@dataclass
class SplitArrays:
    """Embeddings and labels of the pictures of one split.

    Attributes:
        rows: The manifest rows.
        x: Embeddings (n, dim).
        y: Labels (n,).
        sources: Source name of each row (n,).
    """

    rows: list[ManifestRow]
    x: np.ndarray
    y: np.ndarray
    sources: np.ndarray


class GatePipeline:
    """Runs the gate's steps on one work folder."""

    def __init__(self, work_dir: str | Path) -> None:
        """Point at a work folder.

        Args:
            work_dir: E.g. data/gate.
        """
        self.work_dir = Path(work_dir)
        self.dataset = GateDataset(self.work_dir)
        self.cache = EmbeddingCache(self.work_dir / "embeddings")
        self.gate_dir = self.work_dir / "gate"
        self.zero_shot_path = self.work_dir / "zero_shot.npz"

    # ------------------------------------------------------------------ build

    def build(self, sources: Sequence[ImageSource], force: bool = False) -> dict[str, Any]:
        """Write every source's pictures and manifest; skip the unavailable ones.

        Args:
            sources: The sources, in the order they are built.
            force: Rebuild sources that were built already.

        Returns:
            {"built": {name: {split: count}}, "skipped": {name: reason}}.
        """
        built, skipped = {}, {}
        for source in sources:
            try:
                rows = self.dataset.build(source, force=force)
            except SourceUnavailable as error:
                # One missing source must not stop the others: say so loudly.
                logger.warning("Skipping %s: %s", source.name or type(source).__name__, error)
                skipped[source.name or type(source).__name__] = str(error)
                continue
            built[source.name] = dict(Counter(row.split for row in rows))
        logger.info("Build: %s; skipped: %s", built, list(skipped) or "none")
        return {"built": built, "skipped": skipped}

    # ------------------------------------------------------------------ embed

    def embed(self, device: str = "auto", batch_size: int = 16, chunk_size: int = 256,
              embedder: FrozenSiglipEmbedder | None = None) -> int:
        """Embed every built picture that has no cached embedding yet.

        Args:
            device: "auto", "cpu" or "cuda".
            batch_size: Pictures per forward pass.
            chunk_size: Pictures per cache file (the unit of resuming).
            embedder: An embedder to use instead of loading the pinned base.

        Returns:
            How many pictures were embedded now.
        """
        embedder = embedder or FrozenSiglipEmbedder(device=device, batch_size=batch_size)
        self.cache.check_meta(embedder.describe())
        computed = 0
        for source in self.dataset.sources():
            rows = self.dataset.read([source])
            computed += self.cache.embed_source(embedder, self.dataset, rows, chunk_size=chunk_size)
        logger.info("Embed: %d new embeddings", computed)
        return computed

    # -------------------------------------------------------------------- fit

    def arrays(self, split: str) -> SplitArrays:
        """Return the embeddings and labels of one split, every built source."""
        rows = [row for row in self.dataset.read() if row.split == split]
        x = self.cache.load(rows) if rows else np.zeros((0, 768), dtype=np.float32)
        return SplitArrays(rows, x, np.array([row.label for row in rows], dtype=int),
                           np.array([row.source for row in rows]))

    @staticmethod
    def threshold_mask(arrays: SplitArrays, population: str) -> tuple[np.ndarray, str]:
        """Select the validation charts the threshold is set on.

        Args:
            arrays: The validation split.
            population: "real" (real Misviz charts) or "charts" (every chart).

        Returns:
            (mask, description). Falls back to every chart when there are no
            real charts in the split.
        """
        if population == "real":
            mask = arrays.sources == REAL_SOURCE
            if mask.any():
                return mask, f"{REAL_SOURCE} validation charts"
            logger.warning("No %s validation charts: the threshold is set on every chart.", REAL_SOURCE)
        return arrays.y == 1, "every validation chart"

    def fit(self, target_frr: float = DEFAULT_TARGET_FRR, population: str = "real",
            zero_shot: bool = True, seed: int = 0) -> ChartGate:
        """Fit the head on train, set the threshold on val, save the gate.

        Args:
            target_frr: Allowed false-reject rate on the validation charts.
            population: Which validation charts set the threshold ("real" or "charts").
            zero_shot: Also prepare the zero-shot baseline (loads the full SigLIP).
            seed: Solver seed.

        Returns:
            The trained gate (also written to gate/gate.npz).
        """
        train, val = self.arrays("train"), self.arrays("val")
        mask, described = self.threshold_mask(val, population)
        meta_path = self.cache.root / "meta.json"
        metadata = {
            "version": f"chart-gate-{datetime.now(timezone.utc):%Y%m%d}",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "embedder": json.loads(meta_path.read_text()) if meta_path.exists() else {},
            "threshold_rule": {"target_false_reject_rate": target_frr, "population": described,
                               "n": int(mask.sum()), "accept_if": "score >= threshold"},
            "sources": self.dataset.descriptions(),
            "train_counts": dict(Counter(train.sources.tolist())),
            "val_counts": dict(Counter(val.sources.tolist())),
            "software": self._versions(),
        }
        gate = ChartGate.fit(train.x, train.y, val.x, val.y, mask, target_frr=target_frr, seed=seed,
                             metadata=metadata)
        path = gate.save(self.gate_dir)
        logger.info("Fit: C=%s, threshold %.4f on %s (%d) -> %s", gate.metadata["head"]["C"],
                    gate.threshold, described, int(mask.sum()), path)

        if zero_shot:
            baseline = ZeroShotGate.from_pretrained()
            # Same rule as the trained head, so the comparison is fair.
            baseline.threshold = threshold_for_false_reject_rate(baseline.scores(val.x)[mask], target_frr)
            baseline.save(self.zero_shot_path)
            logger.info("Zero-shot: threshold %.4f", baseline.threshold)
        return gate

    @staticmethod
    def _versions() -> dict[str, str]:
        """Library versions, for gate.json."""
        from importlib.metadata import PackageNotFoundError, version

        found = {"python": platform.python_version()}
        for package in ("numpy", "scikit-learn", "torch", "transformers", "datasets"):
            try:
                found[package] = version(package)
            except PackageNotFoundError:
                pass
        return found

    # --------------------------------------------------------------- evaluate

    def evaluate(self, split: str = "test") -> list[GateReport]:
        """Score the trained head (and the zero-shot baseline) on a split.

        Args:
            split: "test" for the report; "val" to inspect the selection.

        Returns:
            The reports; also written to report.json and report.md.
        """
        data = self.arrays(split)
        gate = ChartGate.load(self.gate_dir / GATE_FILE)
        reports = [GateReport.compute("trained head", data.y, gate.scores(data.x), data.sources,
                                      gate.threshold, split)]
        if self.zero_shot_path.exists():
            baseline = ZeroShotGate.load(self.zero_shot_path)
            reports.append(GateReport.compute("zero-shot (SigLIP prompts)", data.y, baseline.scores(data.x),
                                              data.sources, baseline.threshold, split))
        counts = Counter(data.sources.tolist())
        notes = [f"{split} pictures per source: {dict(counts)}.",
                 "Thresholds were set on the validation split, never on these pictures."]
        if min(counts.values(), default=0) < 300:
            notes.append("Small samples: read the 95 % intervals, not only the rates.")
        for report in reports:
            report.notes = notes
        header = (f"Gate `{gate.version}`, threshold rule: {gate.metadata.get('threshold_rule')}. "
                  f"Training pictures: {gate.metadata.get('train_counts')}.")
        json_path, markdown_path = write_reports(reports, self.work_dir, header)
        logger.info("Evaluate: %s, %s", json_path, markdown_path)
        return reports
