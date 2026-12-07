"""Write a run's best weights, with what a server needs to serve them faithfully.

Every export records how the run was trained: ``preprocessing``
(``pad_to_white_square``: the training charts were padded to white squares,
never stretched), ``image_size``, ``selection`` (``binary_macro_f1`` = best
validation epoch, ``last_epoch`` = final weights) and
``trained_on_validation``. A server must prepare uploads the same way, or
refuse the file.

==================  ==========================================================
model               ``export/<run_name>.pt``
==================  ==========================================================
efficientnet_b0     ``chart-check-efficientnet-dual-v2``: the weights under
                    ``weights`` (``features.*``, ``head_binary``,
                    ``head_issues``) + the metadata. The API's
                    ``TorchChartModel`` loads it with ``strict=True`` and pads
                    uploads; an older API cannot load it (no
                    ``model_state_dict`` key), so it never stretches them
siglip_base         ``chart-check-siglip-tail-v2``: the tensors of the API's
                    ``chart-check-siglip-tail-v1`` (last 2 blocks + heads; the
                    frozen part comes from the pinned base model) + the
                    metadata. The v1 server refuses it: it stretches uploads
                    and only knows ``binary_macro_f1`` (see docs/training.md)
siglip_so400m       the same layout, with ``model_id`` so400m and
                    ``tail_blocks`` 6
cnn                 ``{"format": "chart-check-cnn-v1", "model_state_dict"...}``
                    + the metadata (no API serves it)
==================  ==========================================================

A ``.sha256`` file is written next to each export. ``--upload gs://...``
copies the folder with ``gcloud storage cp`` (only when asked).
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import torch

from chart_check.api.predictor import EFFICIENTNET_FORMAT
from chart_check.preprocessing import ISSUE_LABELS, SQUARE_PADDING
from chart_check.training.config import MODEL_PRESETS, ExperimentConfig
from chart_check.training.models.siglip import api_tail_payload
from chart_check.training.runtime import save_atomic

logger = logging.getLogger(__name__)


class Exporter:
    """Export the best checkpoint of a finished run.

    Args:
        run_dir: ``runs/<run_name>``.
    """

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)

    def export(self) -> Path:
        """Write ``export/<run_name>.pt`` (+ ``.sha256``) and return its path."""
        saved = json.loads((self.run_dir / "config.json").read_text(encoding="utf-8"))
        config = ExperimentConfig.from_dict(saved.get("config", saved))
        # The name and hash written when the run started: the run folder may
        # have moved to a machine without its split or manifest files.
        run_name = saved.get("run_name") or config.run_name
        config_hash = saved.get("config_hash") or config.config_hash
        best = torch.load(self.run_dir / "best.pt", map_location="cpu", weights_only=True)
        if best["category_order"] != list(ISSUE_LABELS):
            raise ValueError("Checkpoint issue order differs from ISSUE_LABELS")
        state = best["model_state"]
        info = self._run_info(config, best, run_name, config_hash)
        if config.model == "efficientnet_b0":
            # The weights are exactly the keys of the API's DualHead.
            payload: Any = {"format": EFFICIENTNET_FORMAT, "category_order": list(ISSUE_LABELS), **info,
                            "weights": dict(state)}
        elif config.model.startswith("siglip"):
            preset = MODEL_PRESETS[config.model]
            stage = "real_adaptation" if info["final_validation_domain"] == "real" else "synthetic_only"
            payload = api_tail_payload(state, preset.hf_id, preset.revision, stage=stage,
                                       selection=config.selection_rule)
            payload.update(info)
            if stage != "real_adaptation":
                logger.warning("Last stage validated on synthetic charts: the API refuses this export")
        else:
            payload = {"format": "chart-check-cnn-v1", "category_order": list(ISSUE_LABELS),
                       "model_state_dict": state, **info}
        target = self.run_dir / "export" / f"{run_name}.pt"
        save_atomic(payload, target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        target.with_suffix(".pt.sha256").write_text(f"{digest}  {target.name}\n", encoding="utf-8")
        (self.run_dir / "export" / "export_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        logger.info("Exported %s (sha256 %s)", target, digest[:12])
        return target

    def upload(self, destination: str) -> None:
        """Copy ``export/`` to a bucket folder, e.g. ``gs://charts_models/<run>/``.

        Uses the ``gcloud`` command line (already logged in on Workbench).
        """
        if not destination.startswith("gs://"):
            raise ValueError("The destination must be a gs:// folder")
        files = sorted(str(p) for p in (self.run_dir / "export").iterdir())
        if not files:
            raise FileNotFoundError("Nothing exported yet: run export first")
        destination = destination.rstrip("/") + "/"
        logger.info("Uploading %d files to %s", len(files), destination)
        subprocess.run(["gcloud", "storage", "cp", *files, destination], check=True)

    def _run_info(self, config: ExperimentConfig, best: dict[str, Any], run_name: str,
                  config_hash: str) -> dict[str, Any]:
        """How the run was trained, stored in the export (a server checks some of it)."""
        metrics_path = self.run_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        stages = metrics.get("stages", [])
        return {
            "run_name": run_name,
            "config_hash": config_hash,
            "recipe": config.recipe,
            "split": config.split,
            "seed": config.seed,
            "best_stage": best["stage"],
            "best_epoch": int(best["epoch"]),
            "validation_binary_macro_f1": float(best["score"]),
            "final_validation_domain": metrics.get("final_validation_domain",
                                                   "synthetic" if config.recipe == "synth_only" else "real"),
            "stages": [s.get("stage") for s in stages],
            "selection": config.selection_rule,
            "trained_on_validation": config.train_on_validation,
            "preprocessing": SQUARE_PADDING,
            "image_size": config.resolve().image_size,
        }
