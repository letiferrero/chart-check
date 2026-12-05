#!/usr/bin/env bash
# Python environment for GPU training on a Vertex AI Workbench VM.
#
#   bash scripts/workbench/setup_env.sh          # then: source .venv/bin/activate
#
# Why not `uv sync`: the project's lock file installs TensorFlow (not needed
# for PyTorch training) and the CPU build of PyTorch. Here PyTorch comes from
# the CUDA wheels that match the VM's GPU and driver, and only the training
# libraries are added on top.
#
# Choices:
#   Tesla P4 (2016, compute capability 6.1): recent PyTorch wheels no longer
#     include it, so torch 2.6.0 + torchvision 0.21.0 built for CUDA 12.4.
#   Any newer GPU (T4, L4, A100...): the current PyTorch for CUDA 12.8
#     (needs an NVIDIA driver for CUDA >= 12.8; override with TORCH_INDEX).
#   No GPU: the CPU build (smoke runs only; useful to test the setup).
# Override: TORCH_SPEC="torch==X torchvision==Y" TORCH_INDEX=https://download.pytorch.org/whl/cuXYZ
set -euo pipefail

cd "$(dirname "$0")/../.."

# Step 1: which GPU and which driver?
if command -v nvidia-smi >/dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    DRIVER_CUDA=$(nvidia-smi | grep -o "CUDA Version: [0-9.]*" | awk '{print $3}')
    echo "GPU: ${GPU_NAME} | driver supports CUDA ${DRIVER_CUDA}"
else
    GPU_NAME="none"
    echo "No NVIDIA GPU: the CPU build of PyTorch (only --smoke runs work on a CPU)."
fi

# Step 2: the matching PyTorch build.
if [[ "${GPU_NAME}" == "none" ]]; then
    DEFAULT_SPEC="torch torchvision"
    DEFAULT_INDEX="https://download.pytorch.org/whl/cpu"
elif [[ "${GPU_NAME}" == *"P4"* ]]; then
    DEFAULT_SPEC="torch==2.6.0 torchvision==0.21.0"
    DEFAULT_INDEX="https://download.pytorch.org/whl/cu124"
else
    DEFAULT_SPEC="torch torchvision"
    DEFAULT_INDEX="https://download.pytorch.org/whl/cu128"
fi
TORCH_SPEC=${TORCH_SPEC:-$DEFAULT_SPEC}
TORCH_INDEX=${TORCH_INDEX:-$DEFAULT_INDEX}
echo "PyTorch: ${TORCH_SPEC} from ${TORCH_INDEX}"

# Step 3: uv (official standalone installer) and a fresh virtual environment.
if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
uv venv --python 3.12 .venv
# shellcheck disable=SC1091
source .venv/bin/activate

# Step 4: PyTorch first (from the CUDA index), then everything else.
# shellcheck disable=SC2086
uv pip install ${TORCH_SPEC} --index-url "${TORCH_INDEX}"
uv pip install -e . --no-deps
uv pip install \
    "datasets>=5.2.0" "pandas>=3.1.1" "pillow>=13.0.0" "pyarrow>=21.0.0" "scikit-learn>=1.7.0" \
    "transformers==5.22.1" "huggingface-hub>=2.5.0" \
    "matplotlib>=3.11.2" "plotly>=6.0.0" "umap-learn>=0.5.7" \
    "pytest>=9.2.0" "ipykernel"

# Step 5: the Jupyter kernel for notebooks/05_training_workbench.ipynb.
python -m ipykernel install --user --name chart-check-train --display-name "Chart Check (PyTorch GPU)"

# Step 6: prove it works.
python - <<'PY'
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
from chart_check.training.config import GpuProfile
print(GpuProfile.detect().describe())
PY
echo "Done. Next: source .venv/bin/activate && bash scripts/workbench/sync_data.sh"
