"""One experiment from settings to results: ``Experiment(config).run()``.

The steps, each logged:

1. check the machine (GPU, memory, precision) and seed everything;
2. pick the real charts (split) and run the leak check (``audit.json``);
3. build the recipe's stages (synthetic, real, mix...);
4. build the model and train stage after stage (``stages/<n>_<name>/``),
   each stage starting from the best weights of the one before;
5. predict the validation and test charts with the best weights
   (``predictions_val.parquet``, ``predictions_test.parquet``) and score
   them (``metrics.json``);
6. export the weights for the API (``export/``).

A finished run (``COMPLETE.json``) is skipped; an interrupted run resumes
from its last checkpoint. A changed setting (or another split / manifest
file) gets a new folder name, so a run is never overwritten with different
settings. The folder also records the ordered charts and labels of every
part (``data_identity.json``): before a run is skipped or resumed, the data
is read again and must match, so changed data never reuses old results.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import shutil
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from chart_check.training.config import ExperimentConfig, GpuProfile, ResolvedSettings, write_json_atomic
from chart_check.training.data.dataset import ChartDataset, build_loader
from chart_check.training.data.recipes import DataPart, Recipe, Stage, SyntheticPool
from chart_check.training.data.sources import ArrowChartStore, metadata_frame
from chart_check.training.data.splits import SplitAudit, SplitParts, SplitPlan, balanced_subsample
from chart_check.training.data.transforms import ChartTransform, RealismAugment
from chart_check.training.evaluate import Evaluator
from chart_check.training.labels import TargetEncoder
from chart_check.training.losses import MultiTaskLoss
from chart_check.training.models.base import ChartClassifier
from chart_check.training.models.registry import build_model
from chart_check.training.runtime import seed_everything
from chart_check.training.trainer import StageResult, Trainer, TrainSettings

logger = logging.getLogger(__name__)

DATA_IDENTITY = "data_identity.json"


class Experiment:
    """Train, evaluate and export one configuration.

    Args:
        config: What to train.
        gpu: The machine (detected when ``None``).
    """

    def __init__(self, config: ExperimentConfig, gpu: GpuProfile | None = None) -> None:
        self.config = config
        self.gpu = gpu or GpuProfile.detect()
        self.run_dir = Path(config.runs_root) / config.run_name
        self.cache_root = Path(config.cache_root) if config.cache_root else Path(config.runs_root) / "_cache"

    # Public API -------------------------------------------------------------

    def is_complete(self) -> bool:
        """True when this run already finished."""
        return (self.run_dir / "COMPLETE.json").exists()

    def run(self) -> Path:
        """Run (or resume, or skip) the experiment; returns the run folder.

        Raises:
            RuntimeError: The folder holds a run of other settings, charts
                or labels (or one too old to tell).
        """
        ignore_folder(Path(self.config.runs_root))
        self._check_same_settings()
        split, pool = self._load_data()
        identity = data_identity(split, pool, self.config.label_version)
        self._check_same_data(identity)
        if self.is_complete():
            logger.info("%s is complete: skipped", self.config.run_name)
            return self.run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        # Everything logged during the run is also kept in runs/<name>/train.log.
        handler = logging.FileHandler(self.run_dir / "train.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
        logging.getLogger().addHandler(handler)
        try:
            with self._lock():
                self._run_locked(split, pool, identity)
        finally:
            logging.getLogger().removeHandler(handler)
            handler.close()
        return self.run_dir

    def evaluate_only(self) -> dict[str, Any]:
        """Score ``best.pt`` again (e.g. after a metrics change); rewrites metrics.json."""
        settings, precision = self._prepare_machine()
        model = build_model(self.config, settings)
        saved = torch.load(self.run_dir / "best.pt", map_location="cpu", weights_only=True)
        model.load_checkpoint_state(saved["model_state"])
        model.to(self.gpu.device)
        split, pool = self._load_data()
        self._check_same_data(data_identity(split, pool, self.config.label_version))
        previous = json.loads((self.run_dir / "metrics.json").read_text()) if (self.run_dir / "metrics.json").exists() else {}
        metrics = self._evaluate(model, split, settings, precision)
        metrics.update({k: v for k, v in previous.items() if k not in metrics})
        write_json_atomic(self.run_dir / "metrics.json", metrics)
        return metrics

    # Steps --------------------------------------------------------------------

    def _run_locked(self, split: SplitParts, pool: SyntheticPool | None, identity: dict[str, Any]) -> None:
        """All steps; called with the run folder locked."""
        started = time.perf_counter()
        config = self.config
        # The data identity first: a folder with a config.json always has one.
        if not (self.run_dir / DATA_IDENTITY).exists():
            write_json_atomic(self.run_dir / DATA_IDENTITY, identity)
        self._write_config()
        # Step 1: machine, precision, seeds.
        settings, precision = self._prepare_machine()
        logger.info("Run %s on %s, precision %s", config.run_name, self.gpu.describe(), precision)

        # Step 2: the real charts (read in run()) and the leak check.
        for note in split.notes:
            logger.info("split: %s", note)
        logger.info("split %s: %s", split.mode, split.sizes())

        # Step 3: the recipe's stages.
        stages = Recipe(config.recipe, config.mix_ratio, config.seed).stages(split, pool, settings)
        self._audit(split, pool)

        # Step 4: model and stages.
        model = build_model(config, settings).to(self.gpu.device)
        logger.info("Model %s: %s", config.model, model.trainable_summary())
        transform = ChartTransform(model.preprocessor(), RealismAugment())
        encoder = TargetEncoder(config.label_version)
        results: list[StageResult] = []
        for number, stage in enumerate(stages, start=1):
            stage_dir = self.run_dir / "stages" / f"{number}_{stage.name}"
            results.append(self._train_stage(model, stage, stage_dir, transform, encoder, settings, precision))
        self._promote_final_checkpoints(self.run_dir / "stages" / f"{len(stages)}_{stages[-1].name}")
        self._merge_histories(stages)

        # Step 5: predictions and metrics with the best weights.
        metrics = self._evaluate(model, split, settings, precision, transform, encoder)
        metrics.update({
            "run_name": config.run_name,
            "config": config.to_dict(),
            "resolved": asdict(settings),
            "gpu": self.gpu.describe(),
            "precision": precision,
            "stages": [asdict(r) for r in results],
            "final_validation_domain": stages[-1].validation_domain,
            "seconds": round(time.perf_counter() - started, 1),
        })
        write_json_atomic(self.run_dir / "metrics.json", metrics)

        # Step 6: weights for the API.
        from chart_check.training.export import Exporter

        Exporter(self.run_dir).export()
        write_json_atomic(self.run_dir / "COMPLETE.json", {
            "run_name": config.run_name, "config_hash": config.config_hash,
            "test_caught_at_10pct": metrics["test"]["ours"]["caught_at_10pct_false_warnings"],
            "test_hit_at_2": metrics["test"]["ours"]["hit_at_2"],
            "test_binary_macro_f1": metrics["test"]["team"]["binary"]["macro_f1"],
            "seconds": metrics["seconds"],
        })
        logger.info("Done %s in %.1f min: test caught@10%% %s, Hit@2 %s, binary macro-F1 %.3f",
                    config.run_name, metrics["seconds"] / 60,
                    _pct(metrics["test"]["ours"]["caught_at_10pct_false_warnings"]),
                    _pct(metrics["test"]["ours"]["hit_at_2"]), metrics["test"]["team"]["binary"]["macro_f1"])

    def _check_same_data(self, identity: dict[str, Any]) -> None:
        """Refuse to skip or continue a folder trained on other charts or labels.

        Args:
            identity: ``data_identity()`` of the data as it is now.
        """
        path = self.run_dir / DATA_IDENTITY
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved != identity:
                parts = sorted(set(saved.get("parts", {})) | set(identity["parts"]))
                changed = [p for p in parts if saved.get("parts", {}).get(p) != identity["parts"].get(p)]
                raise RuntimeError(
                    f"{self.run_dir} was made with other charts or labels ({', '.join(changed) or 'format'} "
                    f"changed): its results and checkpoints do not apply. Use another --name or --runs-root."
                )
        elif (self.run_dir / "config.json").exists():
            raise RuntimeError(
                f"{self.run_dir} has no {DATA_IDENTITY} (made by an older version): its charts cannot be "
                "checked. Delete the folder or use another --name."
            )

    def _check_same_settings(self) -> None:
        """Refuse to skip or continue a folder made with other settings."""
        path = self.run_dir / "config.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("config_hash") != self.config.config_hash:
                raise RuntimeError(f"{path} was written with other settings: use another --name")

    def _write_config(self) -> None:
        """Save config.json (once: a resumed run keeps the first one)."""
        path = self.run_dir / "config.json"
        if not path.exists():
            self.config.to_json(path)

    def _prepare_machine(self) -> tuple[ResolvedSettings, str]:
        """GPU checks, backend flags, precision and seeds."""
        self.gpu.check(self.config)
        self.gpu.apply_backend_flags()
        precision = self.gpu.precision(self.config.precision)
        seed_everything(self.config.seed)
        return self.config.resolve(on_gpu=self.gpu.is_gpu), precision

    def _load_data(self) -> tuple[SplitParts, SyntheticPool | None]:
        """The real charts and the synthetic pool of this run (no picture decoded)."""
        config = self.config
        store = ArrowChartStore(config.data_root)
        split = self._split(store)
        pool = None
        if config.uses_synthetic:
            limit = config.smoke_charts * max(1, int(np.ceil(config.mix_ratio))) if config.smoke else None
            pool = SyntheticPool(config.synthetic_pool, store, config.synthetic_metadata, limit=limit, seed=config.seed)
        return split, pool

    def _split(self, store: ArrowChartStore | None = None) -> SplitParts:
        """The real charts of this run (a balanced handful in a smoke run)."""
        config = self.config
        store = store or ArrowChartStore(config.data_root)
        split = SplitPlan(config.split, config.validation_fold, config.team_split_csv).resolve(store)
        if config.smoke:
            n, seed = config.smoke_charts, config.seed
            split = SplitParts(split.mode, balanced_subsample(split.train, n, seed),
                               balanced_subsample(split.val, n, seed), balanced_subsample(split.test, n, seed),
                               split.notes + [f"smoke run: about {n} charts per part"])
        if config.train_on_validation:
            # Reference protocol: the validation charts train too; their scores are only logged.
            from datasets import concatenate_datasets

            split = SplitParts(split.mode, concatenate_datasets([split.train, split.val]), split.val, split.test,
                               split.notes + ["train_on_validation: validation charts also train "
                                              "(validation scores are optimistic, for logging only)"])
        return split

    def _audit(self, split: SplitParts, pool: SyntheticPool | None) -> None:
        """Leak check of the real parts (and synthetic train vs val); audit.json."""
        if self.config.train_on_validation:
            # The validation charts are inside train on purpose: check what matters, train vs test.
            audit = SplitAudit({"train": split.train, "test": split.test})
        else:
            audit = SplitAudit({"train": split.train, "val": split.val, "test": split.test})
        report = audit.run()
        if pool is not None:
            report["synthetic"] = SplitAudit({"synthetic_train": pool.train(), "synthetic_val": pool.val()}).run()
        report["notes"] = split.notes
        audit.log(report)
        audit.save(report, self.run_dir / "audit.json")

    def _datasets(self, parts: list[DataPart], transform: ChartTransform, encoder: TargetEncoder,
                  train: bool) -> list[ChartDataset]:
        """PyTorch datasets for the parts of a stage."""
        return [ChartDataset(p.dataset, encoder, transform, is_synthetic=p.is_synthetic, train=train) for p in parts]

    def _with_cache(self, model: ChartClassifier, datasets: list[ChartDataset], settings: ResolvedSettings,
                    precision: str) -> list[ChartDataset]:
        """SigLIP: read the frozen prefix from the disk cache when possible.

        Augmented charts change every epoch and stay pictures; the loader
        cannot mix tokens and pictures in one batch, so a stage with any
        augmented part keeps pictures for all its training parts.
        """
        from chart_check.training.models.siglip import PrefixCache, SiglipClassifier

        if not (self.config.prefix_cache and isinstance(model, SiglipClassifier)):
            return datasets
        if not all(d.cacheable for d in datasets):
            return datasets
        cache = PrefixCache(self.cache_root / "prefix", model)
        cached = []
        for d in datasets:
            tokens = cache.tokens_for(d, self.gpu.device, batch_size=settings.batch_size * 2,
                                      precision=precision, num_workers=settings.num_workers)
            cached.append(d.with_tokens(tokens))
        return cached

    def _train_stage(self, model: ChartClassifier, stage: Stage, stage_dir: Path, transform: ChartTransform,
                     encoder: TargetEncoder, settings: ResolvedSettings, precision: str) -> StageResult:
        """Data loaders, loss and trainer for one stage."""
        config = self.config
        train_sets = self._with_cache(model, self._datasets(stage.train, transform, encoder, True), settings, precision)
        val_sets = self._with_cache(model, self._datasets([stage.val], transform, encoder, False), settings, precision)
        pin = self.gpu.is_gpu
        train_loader, generator = build_loader(train_sets, settings.batch_size, True, config.seed,
                                               settings.num_workers, pin)
        val_loader, _ = build_loader(val_sets, settings.batch_size * 2, False, config.seed, settings.num_workers, pin)
        train_targets = np.concatenate([d.targets for d in train_sets])
        pos_weight = MultiTaskLoss.positive_weights(train_targets) if config.category_pos_weight else None
        trainer = Trainer(
            model, self.gpu.device, precision,
            TrainSettings(accumulation=settings.accumulation, grad_clip=config.grad_clip,
                          weight_decay=config.weight_decay, patience=settings.patience,
                          lr_patience=config.lr_patience, lr_factor=config.lr_factor,
                          keep_last=config.selection == "last"),
            stage_dir, MultiTaskLoss(pos_weight), config=config.to_dict(),
        )
        result = trainer.fit(stage, train_loader, generator, val_loader, val_sets[0].targets)
        logger.info("Stage %s: best validation binary macro-F1 %.4f at epoch %d (%s)",
                    stage.name, result.best_score, result.best_epoch,
                    "stopped early" if result.stopped_early else "all epochs")
        return result

    def _evaluate(self, model: ChartClassifier, split: SplitParts, settings: ResolvedSettings, precision: str,
                  transform: ChartTransform | None = None, encoder: TargetEncoder | None = None) -> dict[str, Any]:
        """Predict validation and test charts; write predictions and return metrics."""
        transform = transform or ChartTransform(model.preprocessor(), RealismAugment())
        encoder = encoder or TargetEncoder(self.config.label_version)
        evaluator = Evaluator(bootstrap=0 if self.config.smoke else 300, seed=self.config.seed)
        arrays = {}
        # Curated labels (v2/v3) may train and validate, but the test charts are
        # always scored on the original labels: every run meets the same truth.
        encoders = {"val": encoder, "test": TargetEncoder("v1")}
        for name, data in (("val", split.val), ("test", split.test)):
            dataset = self._with_cache(model, [ChartDataset(data, encoders[name], transform)], settings, precision)[0]
            loader, _ = build_loader([dataset], settings.batch_size * 2, False, self.config.seed,
                                     settings.num_workers, self.gpu.is_gpu)
            probabilities = evaluator.predict(model, loader, self.gpu.device, precision)
            frame = evaluator.predictions_frame(dataset.metadata(), dataset.targets, probabilities)
            frame.to_parquet(self.run_dir / f"predictions_{name}.parquet.part", index=False)
            os.replace(self.run_dir / f"predictions_{name}.parquet.part", self.run_dir / f"predictions_{name}.parquet")
            groups = frame["group"].to_numpy() if "group" in frame else None
            arrays[name] = (dataset.targets, probabilities, groups)
        val_y, val_p, val_groups = arrays["val"]
        test_y, test_p, test_groups = arrays["test"]
        return {
            "val": evaluator.report(val_y, val_p, val_groups),
            "test": evaluator.report(test_y, test_p, test_groups, val_targets=val_y, val_probabilities=val_p),
            "charts": {"train": len(split.train), "val": len(split.val), "test": len(split.test)},
            "selection": ("final epoch, constant learning rate" if self.config.selection == "last"
                          else "best epoch on validation binary macro-F1 at threshold 0.5")
                         + "; test never used to choose",
        }

    # Files ----------------------------------------------------------------------

    def _promote_final_checkpoints(self, stage_dir: Path) -> None:
        """best.pt / last.pt of the final stage become the run's best.pt / last.pt."""
        for name in ("best.pt", "last.pt"):
            source, target = stage_dir / name, self.run_dir / name
            if not source.exists():
                continue
            target.unlink(missing_ok=True)
            try:
                os.link(source, target)  # a hard link: no second copy on disk
            except OSError:
                shutil.copy2(source, target)

    def _merge_histories(self, stages: list[Stage]) -> None:
        """One history.csv for the run: the stages' histories one after the other."""
        import pandas as pd

        frames = []
        for number, stage in enumerate(stages, start=1):
            path = self.run_dir / "stages" / f"{number}_{stage.name}" / "history.csv"
            if path.exists():
                frames.append(pd.read_csv(path))
        if frames:
            partial = self.run_dir / "history.csv.part"
            pd.concat(frames, ignore_index=True).to_csv(partial, index=False)
            partial.replace(self.run_dir / "history.csv")

    @contextmanager
    def _lock(self) -> Iterator[None]:
        """Stop a second process from training the same run at the same time."""
        with (self.run_dir / ".lock").open("w") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"{self.run_dir} is being trained by another process") from error
            yield


def data_identity(split: SplitParts, pool: SyntheticPool | None, label_version: str) -> dict[str, Any]:
    """What a run trains and is scored on: the ordered charts and their labels.

    One fingerprint per part (real train / val / test, synthetic train /
    val), each with the label column the run reads: curated labels for
    real train and val, the original labels for test (as ``_evaluate``)
    and for synthetic charts. Two runs with the same identity saw the same
    charts in the same order with the same labels.

    Args:
        split: The real charts of the run.
        pool: The synthetic charts (``None`` without synthetic data).
        label_version: The run's label version.
    """
    encoder = TargetEncoder(label_version)
    parts = {
        "real_train": (split.train, encoder.column(False)),
        "real_val": (split.val, encoder.column(False)),
        "real_test": (split.test, TargetEncoder("v1").column(False)),
    }
    if pool is not None:
        parts["synthetic_train"] = (pool.train(), encoder.column(True))
        parts["synthetic_val"] = (pool.val(), encoder.column(True))
    return {
        "version": 1,
        "split": split.mode,
        "label_version": label_version,
        "parts": {name: chart_fingerprint(dataset, column) for name, (dataset, column) in parts.items()},
    }


def chart_fingerprint(dataset: Any, label_column: str) -> dict[str, Any]:
    """Number of charts and SHA-256 of their ordered ids and labels.

    Args:
        dataset: An Arrow dataset with ``key`` and/or ``misviz_index``.
        label_column: The issue-list column the run reads.
    """
    ids = [c for c in ("key", "misviz_index") if c in dataset.column_names]
    if not ids:
        raise ValueError(f"Charts without key or misviz_index cannot be identified ({dataset.column_names})")
    frame = metadata_frame(dataset, [*ids, label_column])
    rows = [
        [*(str(record[c]) for c in ids), [str(issue) for issue in (record[label_column] if record[label_column] is not None else [])]]
        for record in frame.to_dict("records")
    ]
    digest = hashlib.sha256(json.dumps(rows).encode("utf-8")).hexdigest()
    return {"charts": len(rows), "sha256": digest}


def ignore_folder(folder: Path) -> None:
    """Keep a results folder out of git (checkpoints are hundreds of MB).

    A ``.gitignore`` containing ``*`` inside the folder ignores everything
    in it, without editing the project's own ``.gitignore``.
    """
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / ".gitignore"
    if not marker.exists():
        marker.write_text("# Training results: checkpoints, predictions, logs. Not for git.\n*\n", encoding="utf-8")


def _pct(value: float | None) -> str:
    """A share as a percentage for the logs."""
    return "-" if value is None else f"{100 * value:.1f}%"
