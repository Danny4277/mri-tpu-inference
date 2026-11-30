#!/usr/bin/env bash
# USC CARC Discovery, run once on the LOGIN node (compute nodes may have no internet):
# unpack the repo and scans into ~/mri_bench, build a Python 3.12 venv with the TPU runs' pinned
# versions (CUDA builds), and download the pilot scan and the UNesT bundle into repo/data.
# Usage, with repo.tar.gz, scans.tar.gz and this script in ~/mri_bench:
#   cd ~/mri_bench && bash setup.sh
set -euo pipefail
# The shared login node refuses OpenBLAS's default of one thread per core (it hung importing scipy).
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd ~/mri_bench
chmod 700 ~ ~/mri_bench
rm -rf repo scans && mkdir repo scans
tar -xzf repo.tar.gz -C repo && tar -xzf scans.tar.gz -C scans
(cd scans && sha256sum -c ../repo/scripts/cloud/ds000114_scans.sha256)
# Triton (torch.compile on CUDA) builds a C launcher against Python.h, so the base Python needs its
# headers. CARC's system python3.12 has none (job 14864370 failed every compiled step on that).
if command -v python3.12 >/dev/null && python3.12 -c \
    "import os, sysconfig, sys; sys.exit(not os.path.exists(sysconfig.get_paths()['include'] + '/Python.h'))"; then
  BASE=python3.12
else
  module load conda
  [ -x ~/mri_bench/py312/bin/python3.12 ] || conda create -q -y -p ~/mri_bench/py312 python=3.12
  BASE=~/mri_bench/py312/bin/python3.12
fi
[ -x ~/mri_bench/venv/bin/python3 ] || "$BASE" -m venv ~/mri_bench/venv
PY=~/mri_bench/venv/bin/python3
$PY -m pip install -q --upgrade pip
$PY -m pip install -q "torch==2.13.0" "jax[cuda12]==0.12.1" "flax>=0.12.7" "nibabel>=5.0" \
  "monai==1.6.1" "huggingface_hub>=0.24"
$PY -m pip install -q -e repo --no-deps
$PY -m pip check || true
cd repo
$PY -c "from mri_tpu_bench import data, seg; print(data.fetch_default_scan()); print(seg.fetch_bundle())"
$PY -c "import importlib.metadata as m; [print(p, m.version(p)) for p in ['torch','jax','jaxlib','flax','monai','numpy']]"
echo "setup done: submit with  cd ~/mri_bench && sbatch -A <your_allocation> repo/scripts/carc/a100_job.sbatch"
