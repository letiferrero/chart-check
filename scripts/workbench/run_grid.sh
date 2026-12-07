#!/usr/bin/env bash
# Run a grid of experiments in the background, safe from a closed browser tab.
#
#   bash scripts/workbench/run_grid.sh start setups --models efficientnet_b0 siglip_base
#   bash scripts/workbench/run_grid.sh status setups
#   bash scripts/workbench/run_grid.sh tail setups
#   bash scripts/workbench/run_grid.sh stop setups
#
# The grid skips finished runs and resumes interrupted ones, so "start"
# again after a VM restart simply carries on. Logs and the process id go to
# logs/grid_<preset>.{log,pid}; per-run status to runs/_grids/<preset>.json.
set -euo pipefail

cd "$(dirname "$0")/../.."
ACTION=${1:?usage: run_grid.sh start|status|tail|stop <preset> [grid options]}
PRESET=${2:?usage: run_grid.sh start|status|tail|stop <preset> [grid options]}
shift 2
mkdir -p logs
# Keep the logs out of git without editing the project's .gitignore.
[[ -f logs/.gitignore ]] || printf '*\n' > logs/.gitignore
LOG="logs/grid_${PRESET}.log"
PID_FILE="logs/grid_${PRESET}.pid"

running() {
    [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null
}

case "${ACTION}" in
    start)
        if running; then
            echo "Grid ${PRESET} already running (pid $(cat "${PID_FILE}"))."
            exit 1
        fi
        # nohup: the grid keeps going when the terminal or notebook closes.
        nohup python -m chart_check.training grid --preset "${PRESET}" "$@" >>"${LOG}" 2>&1 &
        echo $! >"${PID_FILE}"
        echo "Started grid ${PRESET} (pid $!). Log: ${LOG}"
        ;;
    status)
        if running; then echo "running (pid $(cat "${PID_FILE}"))"; else echo "not running"; fi
        if [[ -f "runs/_grids/${PRESET}.json" ]]; then
            python - "runs/_grids/${PRESET}.json" <<'PY'
import collections, json, sys
status = json.load(open(sys.argv[1]))
print(dict(collections.Counter(run["status"] for run in status["runs"].values())))
for name, run in status["runs"].items():
    if run["status"] != "done":
        print(f"  {run['status']:8s} {name}  {run.get('error', run.get('reason', ''))[:120]}")
PY
        fi
        grep -E "epoch [0-9]+/|Done |\[[0-9]+/[0-9]+\]" "${LOG}" 2>/dev/null | tail -5 || true
        ;;
    tail)
        tail -n 40 -f "${LOG}"
        ;;
    stop)
        if running; then
            kill "$(cat "${PID_FILE}")"
            echo "Stopped. The current run resumes from its last epoch on the next start."
        else
            echo "not running"
        fi
        ;;
    *)
        echo "unknown action ${ACTION}: start | status | tail | stop" >&2
        exit 1
        ;;
esac
