"""How synthetic charts are used: the recipes and the synthetic pools.

A recipe turns a split into one or more training *stages*. Each stage trains
the same network further, starting from the best checkpoint of the stage
before:

==================  =====================================================
recipe              stages
==================  =====================================================
real                real charts
synth_only          synthetic charts, validated on synthetic charts (the
                    paper's protocol: no real chart before the test)
synth_then_real     synthetic charts, then real charts
mix                 real + synthetic charts in one stage:
                    ``n_synthetic = mix_ratio * n_real``
==================  =====================================================

A model preset with ``warmup_epochs > 0`` (SigLIP base) adds a first stage
that trains only the two heads, as the team did.

Synthetic pools (``SyntheticPool``):

- ``sample_11997``: the balanced sample (``synth_13855/train``) every
  reference model trained on;
- ``all_46164``: all of Misviz-synth's training split (``synth_all/train``);
- ``manifest:<path.jsonl>``: the charts listed in a JSON-lines file, e.g.
  the team's 10k manifest (one ``image_id`` = ``image_path`` per line).

Synthetic validation is always Misviz-synth's ``val`` split (1,858 charts).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from chart_check.training.config import ResolvedSettings
from chart_check.training.data.sources import ArrowChartStore, metadata_frame
from chart_check.training.data.splits import SplitParts, balanced_subsample

logger = logging.getLogger(__name__)

RECIPES = ("real", "synth_only", "synth_then_real", "mix")


@dataclass
class DataPart:
    """An Arrow dataset and whether its charts are synthetic.

    Synthetic charts get the realism augmentation; real charts never do.
    """

    dataset: Any
    is_synthetic: bool

    def __len__(self) -> int:
        return len(self.dataset)


@dataclass
class Stage:
    """One training stage.

    Attributes:
        name: ``warmup``, ``synthetic``, ``real`` or ``mix``.
        train: The training data (several parts for ``mix``).
        val: The validation data that picks the best epoch.
        epochs: Maximum epochs.
        encoder_lr: Learning rate of the backbone (ignored when frozen).
        head_lr: Learning rate of the heads.
        freeze_encoder: Train only the heads.
    """

    name: str
    train: list[DataPart]
    val: DataPart
    epochs: int
    encoder_lr: float
    head_lr: float
    freeze_encoder: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def train_size(self) -> int:
        """Training charts in this stage."""
        return sum(len(part) for part in self.train)

    @property
    def validation_domain(self) -> str:
        """``synthetic`` or ``real``."""
        return "synthetic" if self.val.is_synthetic else "real"


class SyntheticPool:
    """The synthetic charts a recipe may use.

    Args:
        name: ``sample_11997``, ``all_46164`` or ``manifest:<path.jsonl>``.
        store: The Arrow datasets.
        synthetic_metadata: ``misviz_synth.json``; needed for a manifest
            whose lines have an ``image_id`` but no ``misviz_index``.
    """

    def __init__(
        self,
        name: str,
        store: ArrowChartStore,
        synthetic_metadata: str | Path | None = None,
        limit: int | None = None,
        seed: int = 42,
    ) -> None:
        self.name = name
        self.store = store
        self.synthetic_metadata = synthetic_metadata
        # limit: keep only a balanced sample of this many charts (smoke runs).
        self.limit = limit
        self.seed = seed
        self._train: Any = None

    def train(self) -> Any:
        """The synthetic training charts of this pool."""
        if self._train is None:
            if self.name == "sample_11997":
                self._train = self.store.synth_sample["train"]
            elif self.name == "all_46164":
                self._train = self.store.synth_all["train"]
            elif self.name.startswith("manifest:"):
                self._train = self._from_manifest(Path(self.name.split(":", 1)[1]))
            else:
                raise ValueError(f"Unknown synthetic pool {self.name!r}")
            if self.limit:
                self._train = balanced_subsample(self._train, self.limit, self.seed)
        return self._train

    def val(self) -> Any:
        """Misviz-synth's validation split (1,858 charts)."""
        # The same 1,858 charts are in both folders: use the smaller one.
        if (self.store.data_root / "synth_13855").exists():
            val = self.store.synth_sample["val"]
        else:
            val = self.store.synth_all["val"]
        return balanced_subsample(val, self.limit, self.seed) if self.limit else val

    def _from_manifest(self, path: Path) -> Any:
        """Select the charts of a JSON-lines manifest from ``synth_all/train``."""
        manifest = pd.read_json(path, lines=True)
        if "misviz_index" in manifest:
            wanted = manifest.misviz_index.astype(int).tolist()
        else:
            # Map image paths ("png/....png") to their place in misviz_synth.json.
            if not self.synthetic_metadata:
                raise ValueError("A manifest of image paths needs --synthetic-metadata misviz_synth.json")
            entries = json.loads(Path(self.synthetic_metadata).read_text(encoding="utf-8"))
            by_path = {entry["image_path"]: i for i, entry in enumerate(entries)}
            unknown = [i for i in manifest.image_id if i not in by_path]
            if unknown:
                raise ValueError(f"{len(unknown)} manifest ids not in misviz_synth.json, e.g. {unknown[:3]}")
            wanted = [by_path[i] for i in manifest.image_id]
        if len(set(wanted)) != len(wanted):
            raise ValueError(f"{path}: duplicated charts")
        source = self.store.synth_all["train"]
        frame = metadata_frame(source, ["misviz_index"])
        position = {int(m): i for i, m in enumerate(frame.misviz_index)}
        # Every listed chart must be one of Misviz-synth's training charts.
        outside = [m for m in wanted if m not in position]
        if outside:
            raise ValueError(f"{len(outside)} manifest charts are not in synth_all/train, e.g. {outside[:3]}")
        logger.info("Synthetic pool from %s: %d charts", path, len(wanted))
        return source.select(sorted(position[m] for m in wanted))


class Recipe:
    """Turn a split and a synthetic pool into training stages.

    Args:
        name: One of ``RECIPES``.
        mix_ratio: Synthetic charts per real training chart (``mix``).
        seed: Seed of the synthetic sample drawn for ``mix``.
    """

    def __init__(self, name: str, mix_ratio: float = 1.0, seed: int = 42) -> None:
        if name not in RECIPES:
            raise ValueError(f"recipe must be one of {RECIPES}, got {name!r}")
        self.name = name
        self.mix_ratio = mix_ratio
        self.seed = seed

    def stages(self, split: SplitParts, pool: SyntheticPool | None, settings: ResolvedSettings) -> list[Stage]:
        """Build the stages of this recipe.

        Args:
            split: The real charts.
            pool: The synthetic charts (``None`` for ``real``).
            settings: Epochs and learning rates.
        """
        real_val = DataPart(split.val, is_synthetic=False)
        real_stage = Stage("real", [DataPart(split.train, False)], real_val,
                           settings.epochs, settings.encoder_lr, settings.head_lr)
        if self.name == "real":
            stages = [real_stage]
        else:
            if pool is None:
                raise ValueError(f"recipe {self.name} needs a synthetic pool")
            synthetic_stage = Stage(
                "synthetic", [DataPart(pool.train(), True)], DataPart(pool.val(), True),
                settings.synthetic_epochs, settings.synthetic_encoder_lr, settings.synthetic_head_lr,
            )
            if self.name == "synth_only":
                stages = [synthetic_stage]
            elif self.name == "synth_then_real":
                stages = [synthetic_stage, real_stage]
            else:
                stages = [self._mix_stage(split, pool, settings)]
        if settings.warmup_epochs > 0:
            # Heads first, on the first stage's data, with the backbone frozen.
            first = stages[0]
            warmup = Stage("warmup", first.train, first.val, settings.warmup_epochs,
                           encoder_lr=0.0, head_lr=settings.warmup_lr, freeze_encoder=True)
            stages = [warmup, *stages]
        return stages

    def _mix_stage(self, split: SplitParts, pool: SyntheticPool, settings: ResolvedSettings) -> Stage:
        """Real charts + ``mix_ratio`` synthetic charts per real chart."""
        synthetic = pool.train()
        n_real = len(split.train)
        n_synthetic = min(len(synthetic), int(round(self.mix_ratio * n_real)))
        # A fixed random sample of the pool, the same for every epoch.
        rng = np.random.default_rng(self.seed)
        chosen = np.sort(rng.permutation(len(synthetic))[:n_synthetic])
        note = f"mix: {n_real} real + {n_synthetic} synthetic charts ({self.mix_ratio:g} per real chart)"
        logger.info(note)
        return Stage(
            "mix",
            [DataPart(split.train, False), DataPart(synthetic.select(chosen.tolist()), True)],
            DataPart(split.val, False),
            settings.epochs, settings.encoder_lr, settings.head_lr, notes=[note],
        )
