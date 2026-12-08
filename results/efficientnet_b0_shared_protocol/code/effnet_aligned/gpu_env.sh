# Put the venv's CUDA 12 libraries ahead of the system CUDA 13 in /usr/local/cuda (needed outside the notebook kernel).
export LD_LIBRARY_PATH="$(ls -d /home/jupyter/.venvs/effnet-aligned-tf/lib/python3.12/site-packages/nvidia/*/lib | paste -sd:)"
