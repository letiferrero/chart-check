"""Run Letizia Ferrero's recorded SigLIP training code with local paths.

The recorded scripts (results/siglip_shared_protocol/recorded_source) were written for
the team's Vertex AI Workbench (/home/jupyter/...). They are run unchanged:
only their path constants are pointed at this machine, and their Cloud backup
is switched off unless SIGLIP_BACKUP_URI names a gs:// folder.

    python -m chart_check.experiments.siglip_runner real_only split|preflight|prepare|train|test|status
    python -m chart_check.experiments.siglip_runner sequential preflight|prepare|pipeline|status|test
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from .protocol import DATA, SYNTHETIC_PACKAGE
from .registry import REPO

SOURCE = REPO / "results" / "siglip_shared_protocol" / "recorded_source"
RUNS = Path(os.environ.get("CHART_CHECK_RUNS", REPO / "runs"))
WORK = RUNS / "siglip"


def configure():
    sys.path.insert(0, str(SOURCE))
    import real_only
    import sequential

    WORK.mkdir(parents=True, exist_ok=True)
    # The scripts read synthetic images from HOME/siglip_data/raw_data/synthetic/<image_id>.
    link = WORK / "siglip_data" / "raw_data"
    if not link.exists():
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(DATA.resolve(), target_is_directory=True)

    real_only.HOME = WORK
    real_only.ROOT = WORK / "real_only"
    real_only.SPLIT_FILE = real_only.ROOT / "protocol" / "team_real_split.csv"
    real_only.REAL = DATA / "real" / "hf_dataset"
    real_only.CACHE = WORK / "cache_real_only"
    if not real_only.SPLIT_FILE.exists():           # the locked shared split, never re-drawn
        real_only.SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / "results/siglip_shared_protocol/protocol/team_real_split.csv", real_only.SPLIT_FILE)

    sequential.HOME = WORK
    sequential.ROOT = WORK / "sequential"
    sequential.CACHE = WORK / "cache_sequential"
    sequential.PACKAGE = SYNTHETIC_PACKAGE
    sequential.MANIFEST = SYNTHETIC_PACKAGE / "manifests" / "synthetic_train_10k.jsonl"

    if not os.environ.get("SIGLIP_BACKUP_URI", "").startswith("gs://"):
        def keep_local(path, relative=None):
            pass
        real_only.copy_to_drive = keep_local
        sequential.copy_to_drive = keep_local
    return real_only, sequential


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    script, action = argv
    real_only, sequential = configure()
    if script == "real_only":
        {"split": real_only.create_split, "preflight": real_only.preflight, "prepare": real_only.prepare,
         "train": real_only.train, "test": real_only.final_test, "status": real_only.status}[action]()
    else:
        {"preflight": sequential.preflight, "prepare": sequential.prepare, "pipeline": sequential.pipeline,
         "status": sequential.status, "test": sequential.final_test}[action]()


if __name__ == "__main__":
    main()
