"""One-shot final evaluation of A, B and C on the locked 500-image shared real test.

Runs ONLY after every phase is COMPLETE (enforced by Workspace.evaluate) and ONLY with --run-test.
Checkpoints are the ones already selected on validation; nothing here selects, tunes or trains.
Primary (validation binary macro-F1) checkpoints form the comparison; secondary (validation category
macro-F1) checkpoints are evaluated into separate *_SECONDARY_category_selected folders for analysis.

    cd /home/jupyter/efficientnet_aligned && source effnet_aligned/gpu_env.sh
    ~/.venvs/effnet-aligned-tf/bin/python -m effnet_aligned.evaluate_all --run-test --build-cache
"""
import argparse
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "aligned_v1.json"))
    ap.add_argument("--run-test", action="store_true", help="required: touches the locked real test")
    ap.add_argument("--build-cache", action="store_true", help="build the uint8 real-test image cache if missing")
    ap.add_argument("--no-secondary", action="store_true")
    a = ap.parse_args()
    if not a.run_test:
        raise SystemExit("Refusing: pass --run-test to evaluate on the locked real test.")
    from . import comparison
    from .evaluation import predict_split, write_report
    from .experiments import Workspace
    from .gpu import configure_gpu
    from .model import build_model
    from .storage import atomic_write_json
    print(configure_gpu(), flush=True)
    logf = [None]

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        if logf[0]:
            with open(logf[0], "a") as f:
                f.write(line + "\n")
    ws = Workspace(a.config, backup=True, log=log)
    logf[0] = ws.run_dir / "evaluation.log"
    for exp in ("A", "B", "C"):                      # report order A -> B -> C
        if not ws.is_complete("C" if exp == "A" else exp):
            raise SystemExit(f"{exp}: training/selection not COMPLETE; evaluation refused.")
    for exp in ("A", "B", "C"):
        kinds = ["primary"] + ([] if a.no_secondary else ["secondary"])
        for kind in kinds:
            reps, info = ws.evaluate(exp, run_test=True, build_cache=a.build_cache, checkpoint_kind=kind)
            b, c = reps["real_test"]["binary"], reps["real_test"]["categories_conditional"]
            log(f"[{exp} {kind}] real test: binary macro-F1 {b['macro_f1']:.4f} acc {b['accuracy']:.4f} "
                f"AUC {b['roc_auc']:.4f} | conditional category macro-F1 {c['macro_f1']:.4f}")
    # A was selected on synthetic validation; also record its (unselected-on) real-validation score to
    # document the synthetic -> real gap. Pure reporting, no selection.
    out = ws.run_dir / "synthetic_only" / "evaluation"
    import json
    ck = json.loads((out / "evaluated_checkpoint.json").read_text())["checkpoint"]
    model, _, _ = build_model(weights="imagenet", seed=ws.cfg["training"]["seed"])
    split = ws.protocol["real_validation"]
    pred = predict_split(model, ck, split, ws.images("real_validation", a.build_cache), out, ws.protocol.categories, log=log)
    write_report(pred, out, "real_validation", ws.protocol.categories)
    df, missing = comparison.build(ws.run_dir, ws.protocol["real_test"].identity())
    cmp_dir = ws.run_dir / "comparison"
    cmp_dir.mkdir(exist_ok=True)
    df.to_csv(cmp_dir / "comparison_A_B_C.csv", index=False)
    atomic_write_json(cmp_dir / "comparison_A_B_C.json", {"rows": df.to_dict(orient="records"), "missing": missing})
    if ws.backup:
        for f in list(out.glob("*")) + list(cmp_dir.glob("*")) + [logf[0]]:
            ws.backup.enqueue(f)
        ws.backup.wait(timeout=600)
    log(f"comparison written ({len(df)} rows, missing={missing})")
    print("EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
