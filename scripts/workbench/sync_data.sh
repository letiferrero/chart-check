#!/usr/bin/env bash
# Copy the Arrow chart data from the bucket to the VM's disk, then count it.
#
#   bash scripts/workbench/sync_data.sh            # real + synth_13855 (~4 GB)
#   bash scripts/workbench/sync_data.sh --all      # + synth_all (all 46k synthetic charts)
#   bash scripts/workbench/sync_data.sh --real     # real charts only (~350 MB: enough for --recipe real)
#
# Training reads every picture once per epoch: a local copy is much faster
# than the gcsfuse mount. rsync only copies what changed, so running it
# again is cheap.
#   ARROW_URI   source folder (default gs://charts_project/data-chart-check/arrow)
#   DATA_ROOT   local folder  (default data/arrow)
set -euo pipefail

cd "$(dirname "$0")/../.."
ARROW_URI=${ARROW_URI:-gs://charts_project/data-chart-check/arrow}
DATA_ROOT=${DATA_ROOT:-data/arrow}
FOLDERS=(real synth_13855)
if [[ "${1:-}" == "--all" ]]; then
    FOLDERS+=(synth_all)
elif [[ "${1:-}" == "--real" ]]; then
    FOLDERS=(real)
fi

for folder in "${FOLDERS[@]}"; do
    echo "== ${ARROW_URI}/${folder} -> ${DATA_ROOT}/${folder}"
    mkdir -p "${DATA_ROOT}/${folder}"
    gcloud storage rsync --recursive "${ARROW_URI}/${folder}" "${DATA_ROOT}/${folder}"
done

# Count every split and check the label names and the team id map.
python -m chart_check.training check-data --data-root "${DATA_ROOT}"
