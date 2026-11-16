#!/usr/bin/env bash
# Build ~/tpu_venv on the TPU VM: Python 3.12, torch_tpu (brings torch), the suite's
# TPU requirements (jax, libtpu, ...), and what mri-tpu-bench needs (flax, nibabel).
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
if ! command -v python3.12 >/dev/null; then
  sudo apt-get update -q
  if ! sudo apt-get install -y -q python3.12 python3.12-venv; then
    sudo apt-get install -y -q software-properties-common
    sudo add-apt-repository -y ppa:deadsnakes/ppa
    sudo apt-get update -q
    sudo apt-get install -y -q python3.12 python3.12-venv
  fi
fi
[ -x ~/tpu_venv/bin/python3 ] || python3.12 -m venv ~/tpu_venv
PY=~/tpu_venv/bin/python3
$PY -m pip install -q --upgrade pip
$PY -m pip install -q torch_tpu          # brings the matching torch; never install torch first
# The TPU agent suite's requirements-tpu.txt (v0.7.0), inlined.
$PY -m pip install -q "torch>=2.11.0,<2.14" "libtpu>=0.0.44" "jax>=0.10.2" "transformers>=4.40.0" "diffusers>=0.28.0" "tpu-info>=0.7.1" "pandas>=2.0.0" "pytest>=8.0.0" "google-cloud-storage>=2.10.0" "ml_dtypes>=0.5.0"
$PY -m pip install -q "flax>=0.12.7" "nibabel>=5.0"
# Experiment 2: MONAI (needs torch>=2.8, so it keeps torch_tpu's torch) and the bundle download.
$PY -m pip install -q "monai==1.6.1" "huggingface_hub>=0.24"
$PY -m pip check || true
$PY - <<'PY'
import importlib.metadata as md, sys
print("python", sys.version.split()[0])
for p in ["torch", "torch_tpu", "jax", "jaxlib", "libtpu", "flax", "numpy", "nibabel", "monai"]:
    try: print(p, md.version(p))
    except md.PackageNotFoundError: print(p, "MISSING")
PY
$PY -c "import torch, torch_tpu; x = torch.ones(2, 2, device='tpu'); print('torch on tpu:', (x @ x).cpu().tolist())"
$PY -c "import jax; print('jax devices:', jax.devices())"
