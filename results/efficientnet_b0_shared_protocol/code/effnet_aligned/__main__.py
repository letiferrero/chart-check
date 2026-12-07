"""Command-line runner (survives browser disconnects). Training ONLY with an explicit --run-training.

    cd /home/jupyter/efficientnet_aligned
    nohup ~/.venvs/effnet-aligned-tf/bin/python -m effnet_aligned --experiment C --run-training \
        > runs/train_C.out 2>&1 &
    tail -f runs/train_C.out          # or runs/v1_seed42/train.log

Re-running the same command resumes from the latest checkpoint; COMPLETE phases are only restored.
Use the kernel `EfficientNet aligned (TF GPU)` env (it sets LD_LIBRARY_PATH for the CUDA 12 wheels);
from a shell, `source effnet_aligned/gpu_env.sh` first.
"""
import argparse
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "aligned_v1.json"))
    ap.add_argument("--experiment", choices=["C", "B"], required=True)
    ap.add_argument("--run-training", action="store_true", help="required to train; without it only COMPLETE phases are restored")
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--no-backup", action="store_true")
    a = ap.parse_args()
    from .experiments import Workspace
    from .gpu import configure_gpu
    print(configure_gpu(), flush=True)
    logfile = [None]

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        if logfile[0]:
            with open(logfile[0], "a") as f:
                f.write(line + "\n")
    ws = Workspace(a.config, backup=not a.no_backup, log=log)
    ws.run_dir.mkdir(parents=True, exist_ok=True)
    logfile[0] = ws.run_dir / "train.log"
    log(f"status before: {ws.status(a.experiment)}")
    getattr(ws, f"run_{a.experiment}")(run_training=a.run_training, build_cache=a.build_cache)
    log(f"status after: {ws.status(a.experiment)}")


if __name__ == "__main__":
    main()
