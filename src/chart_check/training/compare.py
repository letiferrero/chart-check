"""Compare finished runs: a table, paired differences, seed agreement, ensembles.

Only runs scored on the **same test charts** can be compared (same split).
A difference between two runs counts when its paired 95% interval is on
one side of 0. The interval comes from resampling the test charts by
near-duplicate group (300 times), using the same resample for both runs,
so chart difficulty cancels out.

One seed can move a score by several points, so the verdict between two
setups uses every seed they share: "better" only when *each* seed's
interval is above 0, "worse" when each is below, otherwise "no clear
difference".
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from chart_check.training.config import write_json_atomic
from chart_check.training.evaluate import Evaluator, recall_at_fpr
from chart_check.training.labels import TARGET_NAMES

logger = logging.getLogger(__name__)

# What the paired comparisons look at (all "higher is better").
PAIRED_METRICS = ("caught_at_10pct", "hit_at_2", "binary_macro_f1")


@dataclass
class RunRecord:
    """A finished run: its folder, settings and metrics."""

    name: str
    path: Path
    config: dict[str, Any]
    metrics: dict[str, Any]


def _scores(y: np.ndarray, p: np.ndarray, hits: np.ndarray, misleading: np.ndarray) -> dict[str, float]:
    """The paired metrics on one (resampled) set of charts."""
    return {
        "caught_at_10pct": recall_at_fpr(y, p, 0.10),
        "hit_at_2": float(hits[misleading].mean()) if misleading.any() else np.nan,
        "binary_macro_f1": float(f1_score(y, p >= 0.5, average="macro", labels=[0, 1], zero_division=0)),
    }


def paired_bootstrap(frame_a: pd.DataFrame, frame_b: pd.DataFrame, n: int = 300, seed: int = 42) -> dict[str, Any]:
    """Run A minus run B on the same resampled test charts.

    Args:
        frame_a, frame_b: Prediction frames (``predictions_test.parquet``)
            of the same test charts.
        n: Resamples of near-duplicate groups.
        seed: Random seed.

    Returns:
        Per metric: mean difference, 95% interval, ``better`` (interval
        above 0) and ``worse`` (below 0).
    """
    # Step 1: align the two runs chart by chart.
    a = frame_a.set_index("key").sort_index()
    b = frame_b.set_index("key").sort_index()
    if not a.index.equals(b.index):
        raise ValueError("The two runs were not scored on the same test charts")
    targets = [f"y_{name}" for name in TARGET_NAMES]
    if not a[targets].equals(b[targets]):
        raise ValueError("The two runs were scored on different test labels")
    y = a["y_is_misleading"].to_numpy().astype(int)
    true = a[[f"y_{name}" for name in TARGET_NAMES[1:]]].to_numpy().astype(bool)
    misleading = (y == 1) & true.any(axis=1)

    def hits(frame: pd.DataFrame) -> np.ndarray:
        # Whether one of the 2 top-scored issues is right, per chart.
        scores = frame[[f"p_{name}" for name in TARGET_NAMES[1:]]].to_numpy()
        top2 = np.argsort(-scores, axis=1, kind="stable")[:, :2]
        return np.take_along_axis(true, top2, axis=1).any(axis=1)

    pa, pb = a["p_is_misleading"].to_numpy(), b["p_is_misleading"].to_numpy()
    ha, hb = hits(a), hits(b)
    groups = a["group"].to_numpy() if "group" in a else np.arange(len(a))
    members = list(pd.Series(np.arange(len(a))).groupby(groups).indices.values())
    # Step 2: the same resamples for both runs.
    rng = np.random.default_rng(seed)
    differences = {m: [] for m in PAIRED_METRICS}
    for _ in range(n):
        i = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
        sa = _scores(y[i], pa[i], ha[i], misleading[i])
        sb = _scores(y[i], pb[i], hb[i], misleading[i])
        for m in PAIRED_METRICS:
            differences[m].append(sa[m] - sb[m])
    # Step 3: mean difference and percentile interval.
    full_a = _scores(y, pa, ha, misleading)
    full_b = _scores(y, pb, hb, misleading)
    result = {}
    for m, values in differences.items():
        low, high = np.nanpercentile(values, [2.5, 97.5])
        result[m] = {"a": full_a[m], "b": full_b[m], "diff": float(np.nanmean(values)),
                     "ci95": [float(low), float(high)], "better": bool(low > 0), "worse": bool(high < 0)}
    return result


def seeds_verdict(per_seed: list[dict[str, Any]]) -> dict[str, str]:
    """Combine paired results of several seeds into one word per metric."""
    verdict = {}
    for m in PAIRED_METRICS:
        results = [r[m] for r in per_seed]
        if all(r["better"] for r in results):
            word = "better"
        elif all(r["worse"] for r in results):
            word = "worse"
        else:
            word = "no clear difference"
        verdict[m] = word + ("" if len(results) > 1 else " (1 seed only)")
    return verdict


class RunComparison:
    """Read every finished run of a runs folder.

    Args:
        runs_root: The folder with one sub-folder per run.
    """

    def __init__(self, runs_root: str | Path = "runs") -> None:
        self.runs_root = Path(runs_root)

    def runs(self) -> list[RunRecord]:
        """Finished runs (folders with ``COMPLETE.json`` and ``metrics.json``)."""
        records = []
        for path in sorted(self.runs_root.iterdir()) if self.runs_root.exists() else []:
            if (path / "COMPLETE.json").exists() and (path / "metrics.json").exists():
                metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
                config = metrics.get("config", {})
                records.append(RunRecord(path.name, path, config, metrics))
        return records

    def get(self, name: str) -> RunRecord:
        """One run by folder name."""
        for record in self.runs():
            if record.name == name:
                return record
        raise KeyError(f"No finished run named {name!r} in {self.runs_root}")

    def table(self) -> pd.DataFrame:
        """One row per run: settings and the main test metrics."""
        rows = []
        for r in self.runs():
            test, cfg = r.metrics["test"], r.config
            ours, team = test["ours"], test["team"]
            categories = team.get("categories_on_true_misleading") or {}
            rows.append({
                "run": r.name, "model": cfg.get("model"), "split": cfg.get("split"),
                "recipe": cfg.get("recipe"), "mix_ratio": cfg.get("mix_ratio") if cfg.get("recipe") == "mix" else None,
                "synthetic_pool": cfg.get("synthetic_pool") if cfg.get("recipe") != "real" else None,
                "labels": cfg.get("label_version"), "seed": cfg.get("seed"), "smoke": cfg.get("smoke"),
                "test_charts": ours.get("charts"),
                "caught_at_10pct": ours.get("caught_at_10pct_false_warnings"),
                "hit_at_2": ours.get("hit_at_2"),
                "binary_macro_f1": team["binary"]["macro_f1"],
                "roc_auc": team["binary"]["roc_auc"],
                "category_macro_f1": categories.get("macro_f1_all_12"),
                "hit_at_1": categories.get("hit_at_1"),
                "minutes": round(r.metrics.get("seconds", 0) / 60, 1),
            })
        frame = pd.DataFrame(rows)
        if len(frame):
            frame = frame.sort_values(["split", "caught_at_10pct"], ascending=[True, False]).reset_index(drop=True)
        return frame

    def predictions(self, name: str, part: str = "test") -> pd.DataFrame:
        """A run's prediction frame (``part`` = ``val`` or ``test``)."""
        return pd.read_parquet(self.runs_root / name / f"predictions_{part}.parquet")

    def paired(self, run_a: str, run_b: str, n: int = 300, seed: int = 42) -> dict[str, Any]:
        """Paired bootstrap of two runs on their shared test charts."""
        return paired_bootstrap(self.predictions(run_a), self.predictions(run_b), n=n, seed=seed)

    def seeds_of(self, prefix: str) -> dict[int, str]:
        """Runs ``<prefix>_s<seed>`` (or ``..._s<seed>_h<hash>``), by seed.

        Smoke runs never count. Two runs of one seed (default settings and
        changed ones) are refused: name the setup more precisely.
        """
        pattern = re.compile(re.escape(prefix) + r"_s(\d+)(?:_h[0-9a-f]{6})?$")
        found: dict[int, str] = {}
        for record in self.runs():
            match = pattern.match(record.name)
            if not match:
                continue
            seed = int(match.group(1))
            if seed in found:
                raise ValueError(f"{prefix}: two runs for seed {seed} ({found[seed]}, {record.name})")
            found[seed] = record.name
        return found

    def compare_setups(self, prefix_a: str, prefix_b: str, n: int = 300) -> dict[str, Any]:
        """Setup A vs setup B over the seeds both have.

        Args:
            prefix_a, prefix_b: Run names without the seed, e.g.
                ``siglip_base_track2_synth_then_real`` and
                ``siglip_base_track2_real``.
        """
        seeds_a, seeds_b = self.seeds_of(prefix_a), self.seeds_of(prefix_b)
        shared = sorted(set(seeds_a) & set(seeds_b))
        if not shared:
            raise ValueError(f"No seed shared by {prefix_a} ({sorted(seeds_a)}) and {prefix_b} ({sorted(seeds_b)})")
        per_seed = [self.paired(seeds_a[s], seeds_b[s], n=n, seed=42) for s in shared]
        return {"a": prefix_a, "b": prefix_b, "seeds": shared,
                "per_seed": dict(zip(map(str, shared), per_seed, strict=True)), "verdict": seeds_verdict(per_seed)}


def ensemble(runs_root: str | Path, names: list[str], output_name: str) -> dict[str, Any]:
    """Average the probabilities of several runs (no new training).

    Args:
        runs_root: The runs folder.
        names: Runs scored on the same charts.
        output_name: Folder name of the ensemble (``runs/<output_name>``).

    Returns:
        The ensemble's metrics (also written to ``metrics.json``, with
        ``predictions_val/test.parquet`` and ``COMPLETE.json``, so it shows
        up in ``compare`` like any run).
    """
    runs_root = Path(runs_root)
    comparison = RunComparison(runs_root)
    out = runs_root / output_name
    out.mkdir(parents=True, exist_ok=True)
    evaluator = Evaluator()
    arrays = {}
    for part in ("val", "test"):
        frames = [comparison.predictions(name, part).set_index("key").sort_index() for name in names]
        for frame in frames[1:]:
            if not frame.index.equals(frames[0].index):
                raise ValueError(f"Runs differ in their {part} charts: an ensemble needs the same charts")
        probability_columns = [f"p_{name}" for name in TARGET_NAMES]
        averaged = frames[0].copy()
        averaged[probability_columns] = np.mean([f[probability_columns].to_numpy() for f in frames], axis=0)
        averaged = averaged.reset_index()
        averaged.to_parquet(out / f"predictions_{part}.parquet", index=False)
        targets, probabilities = Evaluator.arrays_from_frame(averaged)
        groups = averaged["group"].to_numpy() if "group" in averaged else None
        arrays[part] = (targets, probabilities, groups)
    first = comparison.get(names[0]).config
    metrics = {
        "run_name": output_name,
        "config": {**first, "recipe": "ensemble", "seed": None, "name": output_name},
        "members": names,
        "val": evaluator.report(*arrays["val"]),
        "test": evaluator.report(*arrays["test"], val_targets=arrays["val"][0], val_probabilities=arrays["val"][1]),
    }
    write_json_atomic(out / "metrics.json", metrics)
    write_json_atomic(out / "COMPLETE.json", {"run_name": output_name, "members": names})
    logger.info("Ensemble of %d runs: test caught@10%% %.3f, Hit@2 %.3f", len(names),
                metrics["test"]["ours"]["caught_at_10pct_false_warnings"] or 0, metrics["test"]["ours"]["hit_at_2"] or 0)
    return metrics
