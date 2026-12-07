"""The training loop of one stage, with checkpoints that survive interruptions.

Every epoch:

1. train on the stage's charts (gradient accumulation, gradient clipping,
   mixed precision on GPUs that support it);
2. predict the validation charts and compute the binary macro-F1 at 0.5
   (the selection score, as in the team's runs);
3. lower the learning rates when the score stops improving
   (``ReduceLROnPlateau``), stop early after ``patience`` epochs without
   improvement;
4. save ``best.pt`` (when the score improved) and ``last.pt`` (always),
   atomically. ``last.pt`` holds everything needed to continue exactly
   where the run stopped: weights, optimizer, scheduler, early-stopping
   counters, history and every random-number state.

Restarting the same experiment resumes from ``last.pt``; a finished stage
(``COMPLETE.json``) is not trained again.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from chart_check.preprocessing import ISSUE_LABELS
from chart_check.training.config import write_json_atomic
from chart_check.training.data.recipes import Stage
from chart_check.training.evaluate import Evaluator
from chart_check.training.losses import MultiTaskLoss
from chart_check.training.models.base import ChartClassifier
from chart_check.training.runtime import autocast, rng_state, save_atomic, set_rng_state

logger = logging.getLogger(__name__)

CHECKPOINT_FORMAT = "chart-check-training-checkpoint-v1"


@dataclass
class TrainSettings:
    """Optimizer and stopping settings shared by every stage.

    Attributes:
        accumulation: Micro-batches per optimizer step.
        grad_clip: Maximum gradient norm.
        weight_decay: AdamW weight decay.
        patience: Epochs without improvement before stopping.
        lr_patience: Epochs without improvement before halving the rates.
        lr_factor: Learning-rate reduction factor.
        min_lr: Smallest learning rate.
        log_every: Log a progress line every this many batches.
        keep_last: Keep the final epoch's weights: no early stopping and no
            learning-rate reduction (the Keras reference protocol).
    """

    accumulation: int = 1
    grad_clip: float = 1.0
    weight_decay: float = 1e-4
    patience: int = 20
    lr_patience: int = 5
    lr_factor: float = 0.5
    min_lr: float = 1e-7
    log_every: int = 50
    keep_last: bool = False


@dataclass
class StageResult:
    """What a finished stage reports."""

    stage: str
    best_epoch: int
    best_score: float
    epochs_run: int
    stopped_early: bool
    seconds: float


class Trainer:
    """Train a ``ChartClassifier`` through one stage.

    Args:
        model: The network (already on ``device``).
        device: ``cuda`` or ``cpu``.
        precision: ``fp32``, ``bf16`` or ``fp16``.
        settings: Optimizer and stopping settings.
        stage_dir: Folder for this stage's checkpoints and history.
        loss_fn: The multi-task loss.
        config: The experiment settings, stored in every checkpoint.
    """

    def __init__(
        self,
        model: ChartClassifier,
        device: str,
        precision: str,
        settings: TrainSettings,
        stage_dir: str | Path,
        loss_fn: MultiTaskLoss,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.device = device
        self.precision = precision
        self.settings = settings
        self.stage_dir = Path(stage_dir)
        self.loss_fn = loss_fn.to(device)
        self.config = config or {}

    # Public API -------------------------------------------------------------

    def fit(
        self,
        stage: Stage,
        train_loader: Any,
        train_generator: torch.Generator,
        val_loader: Any,
        val_targets: np.ndarray,
    ) -> StageResult:
        """Train the stage (or resume it, or skip it when already complete).

        Args:
            stage: Epochs, learning rates, frozen backbone or not.
            train_loader: Shuffled training batches.
            train_generator: The loader's random generator (checkpointed).
            val_loader: Validation batches, in order.
            val_targets: ``(n, 13)`` validation targets, in loader order.

        Returns:
            The stage's best epoch and score. The model holds the best
            weights when this returns.
        """
        complete = self.stage_dir / "COMPLETE.json"
        if complete.exists():
            # A finished stage: load its best weights and move on.
            result = StageResult(**json.loads(complete.read_text(encoding="utf-8")))
            self.load_best()
            logger.info("Stage %s already complete (best epoch %d): skipped", stage.name, result.best_epoch)
            return result

        started = time.perf_counter()
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        # Step 1: which weights train in this stage.
        self.model.set_encoder_trainable(not stage.freeze_encoder)
        groups = self.model.param_groups(stage.encoder_lr, stage.head_lr, stage.freeze_encoder)
        optimizer = torch.optim.AdamW(groups, weight_decay=self.settings.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=self.settings.lr_factor,
            patience=self.settings.lr_patience, min_lr=self.settings.min_lr,
        )
        # fp16 needs loss scaling; bf16 and fp32 do not (the scaler is then a no-op).
        scaler = torch.amp.GradScaler(self.device, enabled=self.precision == "fp16")
        summary = self.model.trainable_summary()
        logger.info("Stage %s: %d training charts, up to %d epochs, encoder lr %g, head lr %g, "
                    "trainable parameters %s", stage.name, stage.train_size, stage.epochs,
                    stage.encoder_lr, stage.head_lr, f"{summary['trainable']:,}")

        # Step 2: resume from last.pt when an earlier attempt was interrupted.
        best, best_epoch, stale, start_epoch, history = -1.0, 0, 0, 1, []
        last = self.stage_dir / "last.pt"
        if last.exists():
            saved = torch.load(last, map_location="cpu", weights_only=True)
            self.model.load_checkpoint_state(saved["model_state"])
            optimizer.load_state_dict(saved["optimizer_state"])
            scheduler.load_state_dict(saved["scheduler_state"])
            scaler.load_state_dict(saved["scaler_state"])
            best, best_epoch, stale = saved["best_score"], saved["best_epoch"], saved["stale"]
            start_epoch, history = saved["epoch"] + 1, saved["history"]
            set_rng_state(saved["rng"])
            train_generator.set_state(saved["loader_rng"])
            logger.info("Resuming stage %s at epoch %d (best %.4f at epoch %d)",
                        stage.name, start_epoch, best, best_epoch)

        # Step 3: the epochs.
        for epoch in range(start_epoch, stage.epochs + 1):
            if stale >= self.settings.patience:
                break
            began = time.perf_counter()
            losses = self._train_one_epoch(stage, train_loader, optimizer, scaler, epoch)
            probabilities = Evaluator.predict(self.model, val_loader, self.device, self.precision)
            scores = Evaluator.quick(val_targets, probabilities)
            score = scores["binary_macro_f1"]
            # keep_last: every epoch replaces the kept weights, the rate stays constant.
            improved = self.settings.keep_last or score > best + 1e-8
            if not self.settings.keep_last:
                scheduler.step(score)
            if improved:
                best, best_epoch, stale = score, epoch, 0
                save_atomic(self._compact(stage, epoch, score, scores), self.stage_dir / "best.pt")
            else:
                stale += 1
            row = {"stage": stage.name, "epoch": epoch, **{f"train_{k}": v for k, v in losses.items()},
                   **{f"val_{k}": v for k, v in scores.items()},
                   "learning_rates": "/".join(f"{g['lr']:.2e}" for g in optimizer.param_groups),
                   "seconds": round(time.perf_counter() - began, 1)}
            history.append(row)
            # last.pt: everything needed to continue after this epoch.
            resume = dict(self._compact(stage, epoch, score, scores),
                          optimizer_state=optimizer.state_dict(), scheduler_state=scheduler.state_dict(),
                          scaler_state=scaler.state_dict(), best_score=best, best_epoch=best_epoch,
                          stale=stale, history=history, rng=rng_state(),
                          loader_rng=train_generator.get_state())
            save_atomic(resume, last)
            self._write_history(history)
            logger.info("%s epoch %d/%d: loss %.4f | val binary macro-F1 %.4f (best %.4f @ %d) | "
                        "category macro-F1 %s | caught@10%% %s | stale %d/%d | %.1f min",
                        stage.name, epoch, stage.epochs, losses["loss"], score, best, best_epoch,
                        _fmt(scores["category_macro_f1"]), _fmt(scores["caught_at_10pct"]),
                        stale, self.settings.patience, row["seconds"] / 60)

        # Step 4: keep the best weights and mark the stage complete.
        if best_epoch == 0:
            raise RuntimeError(f"Stage {stage.name} finished without a single scored epoch")
        self.load_best()
        result = StageResult(stage=stage.name, best_epoch=best_epoch, best_score=best,
                             epochs_run=len(history), stopped_early=stale >= self.settings.patience,
                             seconds=round(time.perf_counter() - started, 1))
        write_json_atomic(complete, asdict(result))
        return result

    def load_best(self) -> None:
        """Load this stage's ``best.pt`` into the model."""
        saved = torch.load(self.stage_dir / "best.pt", map_location="cpu", weights_only=True)
        self.model.load_checkpoint_state(saved["model_state"])
        self.model.to(self.device)

    # Internals --------------------------------------------------------------

    def _train_one_epoch(self, stage: Stage, loader: Any, optimizer: torch.optim.Optimizer,
                         scaler: torch.amp.GradScaler, epoch: int) -> dict[str, float]:
        """One pass over the training charts; returns the mean losses."""
        self.model.train()
        if stage.freeze_encoder:
            # A frozen backbone also keeps its batch-norm statistics fixed.
            for module in self.model.trainable_modules():
                module.eval()
        accumulation = self.settings.accumulation
        batches = len(loader)
        totals = {"loss": 0.0, "binary": 0.0, "issues": 0.0}
        charts = 0
        began = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        trainable = [p for group in optimizer.param_groups for p in group["params"]]
        for step, (inputs, targets) in enumerate(loader):
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            with autocast(self.device, self.precision):
                logits = self.model(inputs)
            loss, parts = self.loss_fn(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Loss is {loss.item()} at epoch {epoch}, batch {step}")
            # Average over the micro-batches of this accumulation window
            # (the last window of the epoch may be shorter).
            window_start = step // accumulation * accumulation
            window = min(accumulation, batches - window_start)
            scaler.scale(loss / window).backward()
            if (step + 1) % accumulation == 0 or step + 1 == batches:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(trainable, self.settings.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            n = len(targets)
            charts += n
            totals["loss"] += float(loss.detach()) * n
            totals["binary"] += parts["binary"] * n
            totals["issues"] += parts["issues"] * n
            if self.settings.log_every and (step + 1) % self.settings.log_every == 0:
                rate = charts / max(time.perf_counter() - began, 1e-6)
                remaining = (batches - step - 1) * n / max(rate, 1e-6)
                logger.info("  %s epoch %d batch %d/%d | %.1f charts/s | epoch ends in %.1f min",
                            stage.name, epoch, step + 1, batches, rate, remaining / 60)
        return {k: v / max(charts, 1) for k, v in totals.items()}

    def _compact(self, stage: Stage, epoch: int, score: float, scores: dict[str, Any]) -> dict[str, Any]:
        """The checkpoint fields shared by ``best.pt`` and ``last.pt``."""
        return {
            "format": CHECKPOINT_FORMAT,
            "family": self.model.family,
            "stage": stage.name,
            "epoch": epoch,
            "score": score,
            "selection": "validation binary macro-F1 at 0.5",
            "validation": scores,
            "category_order": list(ISSUE_LABELS),
            "config": self.config,
            "model_state": self.model.checkpoint_state(),
        }

    def _write_history(self, rows: list[dict[str, Any]]) -> None:
        """This stage's history as CSV (atomic)."""
        path = self.stage_dir / "history.csv"
        partial = path.with_name(path.name + ".part")
        columns = list(dict.fromkeys(key for row in rows for key in row))
        with partial.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        partial.replace(path)


def _fmt(value: float | None) -> str:
    """A score for the log line (``-`` when undefined)."""
    return "-" if value is None else f"{value:.3f}"
