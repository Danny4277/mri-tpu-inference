#!/usr/bin/env bash
# Build ~/gpu_venv on a Google Cloud A100 VM (a2-highgpu-1g, Ubuntu with the NVIDIA driver),
# pinned to the versions the TPU runs used: torch 2.13.0, jax 0.12.1, monai 1.6.1.
# The CUDA runtime comes with the torch and jax wheels; only the driver must be on the VM.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv \
  || { echo "no NVIDIA driver yet: wait a few minutes after creating the VM and rerun"; exit 1; }
if ! command -v python3.12 >/dev/null; then
  sudo apt-get update -q
  if ! sudo apt-get install -y -q python3.12 python3.12-venv; then
    sudo apt-get install -y -q software-properties-common
    sudo add-apt-repository -y ppa:deadsnakes/ppa
    sudo apt-get update -q
    sudo apt-get install -y -q python3.12 python3.12-venv
  fi
fi
[ -x ~/gpu_venv/bin/python3 ] || python3.12 -m venv ~/gpu_venv
PY=~/gpu_venv/bin/python3
$PY -m pip install -q --upgrade pip
$PY -m pip install -q "torch==2.13.0" "jax[cuda12]==0.12.1" "flax>=0.12.7" "nibabel>=5.0" \
  "monai==1.6.1" "huggingface_hub>=0.24"
$PY -m pip check || true
$PY - <<'PY'
import importlib.metadata as md, sys
print("python", sys.version.split()[0])
for p in ["torch", "jax", "jaxlib", "jax-cuda12-plugin", "flax", "numpy", "nibabel", "monai"]:
    try: print(p, md.version(p))
    except md.PackageNotFoundError: print(p, "MISSING")
PY
$PY -c "import torch; print('torch cuda:', torch.cuda.get_device_name(0), torch.version.cuda)"
$PY -c "import jax; print('jax devices:', jax.devices())"
