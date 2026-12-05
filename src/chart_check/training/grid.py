"""Many experiments in a row: named grids, a time estimate, a resumable queue.

Presets (``ExperimentGrid.PRESETS``):

==============  ===============================================================
setups          cnn / efficientnet_b0 / siglip_base / siglip_so400m
                x real / synth_only / synth_then_real x track1 / track2
                x seeds 42, 7 (every model, the same data)
curve           curve_1026 / curve_1526 / curve_2077 x real / synth_then_real
                (does adding real charts help?)
mix             mix 0.25 / 1 / 4 on track 2 (more synthetic than real?)
team_protocol   the team's split (team_1708) with their 10k synthetic
                manifest: real vs synth_then_real
model_size      siglip_base vs siglip_so400m on track 2
reference       efficientnet_b0 / siglip_base / siglip_so400m, track 2, real
                only, with the Keras reference protocol (every training
                chart, final weights): the parity check
smoke           every code path on a few charts (CPU is enough)
==============  ===============================================================

Finished runs are skipped and interrupted ones resume, so the same command
can simply be started again after a crash or a VM restart. Runs the GPU
cannot do (so400m on a 16 GB card) are listed and skipped.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from chart_check.training.config import (
    MODELS,
    ROUGH_CHARTS_PER_SECOND,
    ExperimentConfig,
    GpuProfile,
    write_json_atomic,
)

logger = logging.getLogger(__name__)

# Real training charts per split (before fold 0 is set aside for validation).
TRAIN_CHARTS = {"track1": 526, "official": 526, "track2": 2077, "curve_1026": 1026, "curve_1526": 1526,
                "curve_2077": 2077, "team_official": 131, "team_1708": 1708}
POOL_CHARTS = {"sample_11997": 11997, "all_46164": 46164, "manifest": 10000}


@dataclass(frozen=True)
class GridPreset:
    """The axes of a grid; every combination is one run."""

    models: tuple[str, ...]
    recipes: tuple[str, ...]
    splits: tuple[str, ...]
    seeds: tuple[int, ...] = (42, 7)
    mix_ratios: tuple[float, ...] = (1.0,)
    team_manifest: bool = False
    smoke: bool = False
    # Extra ExperimentConfig settings for every run of the grid.
    settings: tuple[tuple[str, Any], ...] = ()


class ExperimentGrid:
    """Build, estimate and run a grid of experiments.

    Args:
        preset: A key of ``PRESETS``.
        base: Settings shared by every run (paths, precision...): any
            ``ExperimentConfig`` field except the grid's axes.
        models: Keep only these models (default: the preset's).
        seeds: Use these seeds instead of the preset's.
        team_manifest: The team's 10k synthetic manifest (``team_protocol``).
    """

    PRESETS: dict[str, GridPreset] = {
        "setups": GridPreset(MODELS, ("real", "synth_only", "synth_then_real"), ("track1", "track2")),
        "curve": GridPreset(("efficientnet_b0", "siglip_base"), ("real", "synth_then_real"),
                            ("curve_1026", "curve_1526", "curve_2077")),
        "mix": GridPreset(("efficientnet_b0", "siglip_base"), ("mix",), ("track2",), mix_ratios=(0.25, 1.0, 4.0)),
        "team_protocol": GridPreset(("siglip_base",), ("real", "synth_then_real"), ("team_1708",), team_manifest=True),
        "model_size": GridPreset(("siglip_base", "siglip_so400m"), ("real",), ("track2",)),
        "reference": GridPreset(("efficientnet_b0", "siglip_base", "siglip_so400m"), ("real",), ("track2",),
                                settings=(("selection", "last"), ("train_on_validation", True))),
        "smoke": GridPreset(("cnn", "efficientnet_b0", "siglip_base"), ("real", "synth_then_real", "mix"),
                            ("track2",), seeds=(42,), mix_ratios=(4.0,), smoke=True),
    }

    def __init__(
        self,
        preset: str,
        base: dict[str, Any] | None = None,
        models: list[str] | None = None,
        seeds: list[int] | None = None,
        team_manifest: str | None = None,
    ) -> None:
        if preset not in self.PRESETS:
            raise ValueError(f"grid preset must be one of {sorted(self.PRESETS)}")
        self.name = preset
        self.preset = self.PRESETS[preset]
        self.base = dict(base or {})
        self.models = tuple(models) if models else self.preset.models
        self.seeds = tuple(seeds) if seeds else self.preset.seeds
        self.team_manifest = team_manifest
        if self.preset.team_manifest and not team_manifest:
            raise ValueError("The team_protocol grid needs --team-manifest synthetic_train_10k.jsonl")

    def configs(self) -> list[ExperimentConfig]:
        """Every run of the grid, in the order they will run."""
        configs = []
        axes = itertools.product(self.preset.splits, self.models, self.preset.recipes, self.seeds)
        for split, model, recipe, seed in axes:
            ratios = self.preset.mix_ratios if recipe == "mix" else (1.0,)
            for ratio in ratios:
                values = dict(self.base, model=model, recipe=recipe, split=split, seed=seed, mix_ratio=ratio)
                values.update(self.preset.settings)
                if self.preset.smoke:
                    values["smoke"] = True
                if self.preset.team_manifest:
                    values["synthetic_pool"] = f"manifest:{self.team_manifest}"
                configs.append(ExperimentConfig(**values))
        return configs

    def estimate(self, gpu: GpuProfile) -> pd.DataFrame:
        """A rough upper bound of each run's time on this GPU.

        Upper bound: every stage runs all its epochs (early stopping usually
        ends sooner). SigLIP real stages read the prefix cache (about 3x
        faster). Treat the numbers as an order of size.
        """
        rows = []
        for config in self.configs():
            done = (Path(config.runs_root) / config.run_name / "COMPLETE.json").exists()
            try:
                gpu.check(config)
                allowed = ""
            except RuntimeError as error:
                allowed = str(error).split(". ")[0]
            hours = None if allowed else self._hours(config, gpu)
            rows.append({"run": config.run_name, "done": done, "skip_reason": allowed or None,
                         "hours_up_to": None if hours is None else round(hours, 2)})
        return pd.DataFrame(rows)

    @staticmethod
    def _hours(config: ExperimentConfig, gpu: GpuProfile) -> float:
        """Rough hours for one run (all epochs, validation included)."""
        settings = config.resolve(on_gpu=gpu.is_gpu)
        speed = ROUGH_CHARTS_PER_SECOND[config.model][gpu.gpu_class]
        if speed <= 0:
            return float("inf")
        siglip = config.model.startswith("siglip")
        real = (TRAIN_CHARTS[config.split] if not config.smoke else config.smoke_charts) * 0.8
        pool_name = "manifest" if config.synthetic_pool.startswith("manifest:") else config.synthetic_pool
        synthetic = POOL_CHARTS[pool_name] if not config.smoke else config.smoke_charts
        seconds = 0.0
        cached = 3.0 if (siglip and config.prefix_cache) else 1.0
        if config.recipe in ("real", "synth_then_real"):
            seconds += real * settings.epochs / (speed * cached)
        if config.recipe in ("synth_only", "synth_then_real"):
            seconds += synthetic * settings.synthetic_epochs / speed
        if config.recipe == "mix":
            seconds += real * (1 + config.mix_ratio) * settings.epochs / speed
        if settings.warmup_epochs:
            seconds += real * settings.warmup_epochs / (speed * cached)
        if siglip and config.prefix_cache and config.recipe != "synth_only":
            # Building the cache: one forward pass over train, validation and test.
            seconds += (real / 0.8 + 600) / (2 * speed)
        # + validation each epoch and the final predictions: about 25% more.
        return seconds * 1.25 / 3600

    def run(self, gpu: GpuProfile | None = None, stop_on_error: bool = False) -> dict[str, Any]:
        """Run every configuration, one after the other.

        Args:
            gpu: The machine (detected when ``None``).
            stop_on_error: Stop at the first failed run (default: log it and
                go on with the next one).

        Returns:
            Status per run: ``done``, ``skipped``, ``failed``.
        """
        from chart_check.training.experiment import Experiment

        gpu = gpu or GpuProfile.detect()
        configs = self.configs()
        status: dict[str, Any] = {"grid": self.name, "gpu": gpu.describe(), "runs": {}}
        status_path = Path(configs[0].runs_root) / "_grids" / f"{self.name}.json"
        for number, config in enumerate(configs, start=1):
            logger.info("[%d/%d] %s", number, len(configs), config.run_name)
            try:
                gpu.check(config)
            except RuntimeError as error:
                logger.warning("Skipped: %s", error)
                status["runs"][config.run_name] = {"status": "skipped", "reason": str(error)}
                continue
            try:
                Experiment(config, gpu).run()
                status["runs"][config.run_name] = {"status": "done"}
            except Exception as error:  # noqa: BLE001  (one failed run must not stop the queue)
                logger.exception("Run %s failed", config.run_name)
                status["runs"][config.run_name] = {"status": "failed", "error": repr(error)}
                if stop_on_error:
                    write_json_atomic(status_path, status)
                    raise
            write_json_atomic(status_path, status)
        counts = pd.Series([v["status"] for v in status["runs"].values()]).value_counts().to_dict()
        logger.info("Grid %s finished: %s", self.name, counts)
        return status


def describe_presets() -> str:
    """A short text listing the grid presets and their run counts."""
    lines = []
    for name, preset in ExperimentGrid.PRESETS.items():
        runs = len(preset.models) * len(preset.recipes) * len(preset.splits) * len(preset.seeds)
        if "mix" in preset.recipes:
            runs = runs // len(preset.recipes) * (len(preset.recipes) - 1 + len(preset.mix_ratios))
        lines.append(f"{name:14s} {runs:3d} runs  models={','.join(preset.models)}")
    return "\n".join(lines)

