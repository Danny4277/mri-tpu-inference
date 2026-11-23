"""Generate notebooks/colab_pilot.ipynb (kept as a script so the notebook is reviewable)."""

import json
import sys

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append(
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": text.strip("\n"),
        }
    )


md("""
# Colab pilot: 3D MRI inference on TPU, GPU and CPU

Experiment 1 pilot. The same notebook runs on each Colab runtime: switch with
**Runtime → Change runtime type** (TPU v6e, T4 GPU, CPU) and run the matching section.

* Code lives in the `mri-tpu-inference` package; this notebook only calls its CLI.
* Each benchmark runs in its **own process** (`!python -m ...`), so only one framework
  holds the accelerator at a time.
* Results are written to Google Drive, so runs from different runtimes end up in one place.

**One-time setup (private repo):** create a fine-grained GitHub token with *read-only
Contents* access to `mri-tpu-inference`, then add it in Colab's **🔑 Secrets** panel
as `GITHUB_TOKEN` and enable notebook access.
""")

md("## 1. Setup (run on every runtime)")
code("""
import base64, os, subprocess
from google.colab import drive, userdata

drive.mount("/content/drive")

REPO = "Danny4277/mri-tpu-inference"
REPO_DIR = "/content/mri-tpu-inference"
token = userdata.get("GITHUB_TOKEN").strip()
# Pass the token as an HTTP header through the environment, never in the URL or argv,
# so it can't appear in error messages, the saved remote or the process list.
basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_COUNT": "1",
       "GIT_CONFIG_KEY_0": "http.https://github.com/.extraHeader",
       "GIT_CONFIG_VALUE_0": f"Authorization: Basic {basic}"}


def git(*args, cwd=None):
    result = subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        msg = result.stderr.replace(token, "***").replace(basic, "***")
        raise RuntimeError(
            f"git {args[0]} failed:\\n{msg}\\nCheck that the GITHUB_TOKEN secret is a fine-grained "
            f"token whose Repository access includes {REPO} with Contents: Read-only, and "
            "that notebook access is switched on for the secret.")


# Always run the latest main: clone on a fresh runtime, otherwise update the existing copy
# (an old copy left over from an earlier session would silently run old code).
if not os.path.exists(REPO_DIR):
    git("clone", f"https://github.com/{REPO}.git", REPO_DIR)
    print(f"cloned {REPO}")
else:
    git("fetch", "origin", "main", cwd=REPO_DIR)
    git("reset", "--hard", "origin/main", cwd=REPO_DIR)
    print(f"updated {REPO} to origin/main")

%cd {REPO_DIR}
# Colab already ships numpy, nibabel, jax and torch; install only this package.
!pip install -q -e . --no-deps
# Flax older than 0.12.7 calls jax.core.get_opaque_trace_state, which JAX 0.11 removed.
# pip leaves Colab's JAX alone and only replaces Flax if it is too old.
!pip install -q "flax>=0.12.7"
!python -c "import jax, flax, torch; print('jax', jax.__version__, '| flax', flax.__version__, '| torch', torch.__version__)"
!git log -1 --oneline
""")
code("""
import jax
RUNTIME = jax.default_backend()  # "tpu", "gpu" or "cpu"
DEVICE = {"gpu": "cuda"}.get(RUNTIME, RUNTIME)
RESULTS = f"/content/drive/MyDrive/mri-tpu-inference/results/{DEVICE}"
os.makedirs(RESULTS, exist_ok=True)
print(RUNTIME, jax.devices(), "->", RESULTS)
""")

md("""
## 2. TPU runtime (v6e)

### 2a. JAX: batch-size and precision sweep
`--matmul-precision highest` is the test of whether the earlier batch-shape drift comes
from reduced-precision matrix multiplies on the TPU.
""")
code("""
assert RUNTIME == "tpu"
SWEEP = "--batch-sizes 100 250 500 1000 2000 10000 --dtypes fp32 bf16 --repeats 10"
!python -m mri_tpu_bench bench --framework jax --device tpu {SWEEP} --out {RESULTS}
!python -m mri_tpu_bench bench --framework jax --device tpu {SWEEP} --matmul-precision highest --out {RESULTS}
""")

md("""
### 2b. PyTorch on TPU with TorchTPU

The official docs install TorchTPU with `pip install torch_tpu` on a Cloud TPU VM with
Python 3.12 ([get started](https://github.com/google-pytorch/torch_tpu/blob/main/docs/get_started_on_a_vm.md)).
They do **not** document installing it on Colab, so check this cell's output carefully.
If it fails, compare with the official Colab notebook:
[intro_to_torchtpu.ipynb](https://colab.research.google.com/github/google-pytorch/torch_tpu/blob/0.2.0-docs/docs/notebooks/intro_to_torchtpu.ipynb).
""")
code("""
!python --version
!pip install torch_tpu
!python -c "import torch; x = torch.ones(2, 2, device='tpu'); print((x @ x).cpu())"
""")
md("""
Three execution modes, as described in the
[TorchTPU execution model docs](https://github.com/google-pytorch/torch_tpu/blob/main/docs/torchtpu_execution_model.md):

* `eager`: default strict eager mode.
* `defer_fuse`: optimized eager mode (`TORCH_TPU_DEFER_AND_FUSE=1`).
* `compile`: `torch.compile(model, backend="tpu")`.

TorchTPU's default fp32 matmul precision is a single bf16 pass ("medium"). `high` and `highest` use
3 and 6 passes ([numerical precision docs](https://github.com/google-pytorch/torch_tpu/blob/main/docs/numerical_precision.md)).
""")
code("""
for mode in ["compile", "defer_fuse", "eager"]:
    !python -m mri_tpu_bench bench --framework torch --device tpu --mode {mode} {SWEEP} --out {RESULTS}
!python -m mri_tpu_bench bench --framework torch --device tpu --mode compile {SWEEP} --matmul-precision highest --out {RESULTS}
""")

md("## 3. GPU runtime (T4, L4 or A100)")
code("""
assert RUNTIME == "gpu"
SWEEP = "--batch-sizes 100 250 500 1000 2000 10000 --dtypes fp32 bf16 --repeats 10"
!nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
!python -m mri_tpu_bench bench --framework jax --device cuda {SWEEP} --out {RESULTS}
!python -m mri_tpu_bench bench --framework torch --device cuda --mode compile {SWEEP} --out {RESULTS}
!python -m mri_tpu_bench bench --framework torch --device cuda --mode eager {SWEEP} --out {RESULTS}
""")

md("""
Full fp32 on the GPU. By default Ampere and newer GPUs (A100, L4, H100) run fp32 convolutions
in TF32, so the cells above are reduced precision. `--matmul-precision highest` turns TF32 off
for JAX and for PyTorch (matmuls and cuDNN convolutions); the results record the TF32 flags.
""")
code("""
assert RUNTIME == "gpu"
SWEEP_FP32 = "--batch-sizes 100 250 500 1000 2000 10000 --dtypes fp32 --repeats 10"
!python -m mri_tpu_bench bench --framework jax --device cuda {SWEEP_FP32} --matmul-precision highest --out {RESULTS}
!python -m mri_tpu_bench bench --framework torch --device cuda --mode compile {SWEEP_FP32} --matmul-precision highest --out {RESULTS}
""")

md("""
## 4. CPU runtime

Each 10,000-patch run takes roughly 20 s on Colab's CPU, so this section uses fewer
configurations (about 15 minutes per framework).
""")
code("""
assert RUNTIME == "cpu"
CPU_SWEEP = "--batch-sizes 1000 10000 --dtypes fp32 --repeats 5 --warmup 1"
!lscpu | grep -E "Model name|^CPU\\(s\\)"
!python -m mri_tpu_bench bench --framework jax --device cpu {CPU_SWEEP} --out {RESULTS}
!python -m mri_tpu_bench bench --framework torch --device cpu --mode eager {CPU_SWEEP} --out {RESULTS}
""")

md("""
## 5. Reference and comparison (any runtime, after the runs above)

The float64 reference is computed once on CPU with PyTorch. Every saved output is then
compared against it.
""")
code("""
ROOT = "/content/drive/MyDrive/mri-tpu-inference/results"
REF = f"{ROOT}/reference_fp64.npy"
if not os.path.exists(REF):
    !python -m mri_tpu_bench reference --out {REF}
!python -m mri_tpu_bench compare --reference {REF} --results {ROOT} --out {ROOT}/numerics.csv
""")

md("## 6. Summary table")
code("""
import glob, json
import pandas as pd

rows = []
for path in glob.glob(f"{ROOT}/*/*/summary.jsonl"):
    meta = json.load(open(os.path.join(os.path.dirname(path), "run.json")))
    for line in open(path):
        r = json.loads(line)
        r["device_kind"] = meta["environment"]["device_kind"]
        rows.append(r)

perf = pd.DataFrame(rows)
cols = ["device_kind", "framework", "mode", "matmul_precision", "name", "status",
        "median_ms", "ci95_ms", "std_ms", "throughput_per_s", "first_call_s", "error"]
# Configurations that ran out of memory show status "failed" and the error.
perf = perf.reindex(columns=cols).sort_values(["device_kind", "framework", "mode", "name"])
perf.to_csv(f"{ROOT}/performance.csv", index=False)
display(perf)
display(pd.read_csv(f"{ROOT}/numerics.csv"))
""")

md("""
## 7. Experiment 2: MONAI UNesT whole-brain segmentation (GPU runtime)

The pretrained `wholeBrainSeg_Large_UNEST_segmentation` bundle (MONAI model zoo, 133 brain
structures) on the pilot T1 scan: 196 sliding windows of 96^3, overlap 0.7, 4 windows per
batch, as the bundle runs it. One volume takes a few seconds on an A100. Label maps are
compared on the host with `mri-bench seg-compare` against the full-fp32 CPU reference.
""")
code("""
assert RUNTIME == "gpu"
!pip install -q "monai==1.6.1" "huggingface_hub>=0.24"
SEG = "/content/drive/MyDrive/mri-tpu-inference/seg_results"
!python -m mri_tpu_bench seg --device cuda --mode compile --dtypes fp32 bf16 --out {SEG}
!python -m mri_tpu_bench seg --device cuda --mode compile --dtypes fp32 --matmul-precision highest --out {SEG}
!python -m mri_tpu_bench seg --device cuda --mode eager --dtypes fp32 --out {SEG}
!cd {SEG} && zip -qr /content/exp2_gpu.zip . && echo zipped
from google.colab import files; files.download("/content/exp2_gpu.zip")
""")

md("""
## 8. Experiment 1b: model-width sweep (GPU runtime)

The same patch CNN at 1x, 2x, 4x and 8x the channels (74k to 4.5M parameters), matching
`scripts/cloud/tpu_width_sweep.sh` on the TPU: default fp32 (TF32 convolutions) and bf16 for
JAX and compiled PyTorch, and true fp32 (`highest`, TF32 off) for JAX. It asks whether the
TPU catches up with the A100 once the model is large enough to fill it. About 15-25 minutes
on an A100; a width that runs out of memory at 10,000 patches is logged and skipped.
""")
code("""
assert RUNTIME == "gpu"
WIDTH = "/content/drive/MyDrive/mri-tpu-inference/width_results"
BS = "--batch-sizes 250 1000 2000 10000 --repeats 10"
!nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
for w in [1, 2, 4, 8]:
    W = f"weights/width{w}.npz"
    !python -m mri_tpu_bench export-weights --width {w} --out {W}
    !python -m mri_tpu_bench bench --framework jax --device cuda --weights {W} {BS} --dtypes fp32 bf16 --out {WIDTH}
    !python -m mri_tpu_bench bench --framework jax --device cuda --weights {W} {BS} --dtypes fp32 --matmul-precision highest --out {WIDTH}
    !python -m mri_tpu_bench bench --framework torch --device cuda --mode compile --weights {W} {BS} --dtypes fp32 bf16 --out {WIDTH}
!cd {WIDTH} && zip -qr /content/exp1b_gpu.zip . && echo zipped
from google.colab import files; files.download("/content/exp1b_gpu.zip")
""")

md("""
## 9. Experiment 1b, tuned tier: patch extraction (GPU runtime)

The JAX runs of section 8 with each patch-extraction method (`--gather`): `slice` (the original
per-patch `dynamic_slice`) and one `lax.gather` per batch reading single voxels (`index`),
32-voxel rows, 32x32 planes or whole 32^3 blocks. Matches `scripts/cloud/tpu_gather_sweep.sh`
on the TPU. About 30-45 minutes on an A100.
""")
code("""
assert RUNTIME == "gpu"
GATHER = "/content/drive/MyDrive/mri-tpu-inference/gather_results"
BS = "--batch-sizes 250 1000 2000 10000 --repeats 10"
!nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
for w in [1, 2, 4, 8]:
    !python -m mri_tpu_bench export-weights --width {w} --out weights/width{w}.npz
for w in [1, 2, 4, 8]:
    for g in ["slice", "index", "rows", "planes", "block"]:
        !python -m mri_tpu_bench bench --framework jax --device cuda --weights weights/width{w}.npz --gather {g} {BS} --dtypes fp32 bf16 --out {GATHER}
for w in [1, 8]:
    for g in ["slice", "index", "rows", "planes", "block"]:
        !python -m mri_tpu_bench bench --framework jax --device cuda --weights weights/width{w}.npz --gather {g} {BS} --dtypes fp32 --matmul-precision highest --out {GATHER}
!cd {GATHER} && zip -qr /content/exp1b_gather_gpu.zip . && echo zipped
from google.colab import files; files.download("/content/exp1b_gather_gpu.zip")
""")

md("""
## 10. "high" precision (GPU runtime)

`--matmul-precision high` next to default and `highest`, matching `scripts/cloud/tpu_high.sh`
(Experiment 1) and the precision steps of `scripts/cloud/tpu_seg_compile.sh` (Experiment 2).
On the TPU "high" is 3 bf16 passes; on the A100 it allows TF32 matmuls, and cuDNN convolutions
use TF32 unless `highest` turns it off, so "high" may match default here: this records it.
Width 1 is compared against the float64 reference; width 8 is timed only. About 20 minutes.
""")
code("""
assert RUNTIME == "gpu"
!pip install -q "monai==1.6.1" "huggingface_hub>=0.24"
HIGH = "/content/drive/MyDrive/mri-tpu-inference/high_results"
BS = "--batch-sizes 250 1000 2000 10000 --repeats 10"
!nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
!python -m mri_tpu_bench export-weights --width 8 --out weights/width8.npz
for prec in ["default", "high", "highest"]:
    !python -m mri_tpu_bench bench --framework jax --device cuda {BS} --dtypes fp32 --matmul-precision {prec} --out {HIGH}/w1
    !python -m mri_tpu_bench bench --framework torch --device cuda --mode compile {BS} --dtypes fp32 --matmul-precision {prec} --out {HIGH}/w1
    !python -m mri_tpu_bench bench --framework jax --device cuda --weights weights/width8.npz {BS} --dtypes fp32 --matmul-precision {prec} --out {HIGH}/w8
    !python -m mri_tpu_bench bench --framework torch --device cuda --mode compile --weights weights/width8.npz {BS} --dtypes fp32 --matmul-precision {prec} --out {HIGH}/w8
!python -m mri_tpu_bench reference --out {HIGH}/reference_fp64.npy
!python -m mri_tpu_bench compare --reference {HIGH}/reference_fp64.npy --results {HIGH}/w1 --out {HIGH}/numerics_high.csv
!python -m mri_tpu_bench seg --device cuda --mode compile --dtypes fp32 --matmul-precision high --out {HIGH}/seg
!cd {HIGH} && zip -qr /content/high_gpu.zip . && echo zipped
from google.colab import files; files.download("/content/high_gpu.zip")
""")

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "TPU",
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
with open(sys.argv[1], "w") as f:
    json.dump(nb, f, indent=1)
    f.write("\n")
