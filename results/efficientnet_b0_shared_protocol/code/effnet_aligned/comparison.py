"""Compact A/B/C comparison from PRIMARY (validation binary-macro-F1-selected) checkpoints only."""
import json
from pathlib import Path

import pandas as pd

from .evaluation import comparison_row

ROWS = [("A synthetic-only (C's synthetic-stage checkpoint)", "synthetic_only/evaluation", "sequential", ["synthetic_head_warmup", "synthetic_adaptation"],
         "10,000 shared synthetic", "1,858 original synthetic val"),
        ("B real-only", "real_only/evaluation", "real_only", ["head_warmup", "real_adaptation"],
         "1,708 shared real train", "395 shared real val"),
        ("C sequential synthetic -> real", "sequential/evaluation", "sequential", ["synthetic_head_warmup", "synthetic_adaptation", "real_adaptation"],
         "10,000 synthetic, then 1,708 real", "synthetic val (stage 1), then 395 real val (stage 2)")]


def build(run_dir, test_identity: dict):
    run_dir = Path(run_dir)
    rows, missing = [], []
    for name, ev, exp, phases, train, val in ROWS:
        f = run_dir / ev / "metrics_real_test.json"
        ck = run_dir / ev / "evaluated_checkpoint.json"
        if not f.exists():
            missing.append(name); continue
        rep = json.loads(f.read_text())
        c = json.loads(ck.read_text())
        assert "PRIMARY" in c["selection"], "only primary checkpoints may enter the comparison"
        epochs = {p: json.loads((run_dir / exp / p / "COMPLETE.json").read_text()) for p in phases}
        arch = epochs[phases[-1]]["architecture"]
        info = {"training_data": train, "checkpoint_selection_validation": val,
                "epochs_completed_per_phase": "; ".join(f"{p}: {i['epochs_completed']} (best {i['best_epoch']})" for p, i in epochs.items()),
                "total_params": arch["total_params"], "trainable_params_final_phase": arch["trainable_params"],
                "checkpoint_sha256": c["sha256"][:16]}
        rows.append(comparison_row(name, rep, info))
    df = pd.DataFrame(rows)
    if df.empty:
        return df, missing
    df.insert(1, "common_test", f"{test_identity['n']} shared real test images, ids sha256 {test_identity['ids_sha256'][:16]}")
    return df, missing
