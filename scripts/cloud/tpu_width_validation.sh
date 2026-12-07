#!/usr/bin/env bash
# Task 4B on a Cloud TPU v6e-1: numerical validation of the patch CNN at widths 1, 2, 4 and 8
# with the SHARED weight files that the final CARC A100 job also uses, so the two accelerators
# run bit-identical weights. Outputs are saved and compared on the Mac against the float64 CPU
# references (final_carc/references/reference_w{1,2,4,8}_fp64.npy); no reference runs here.
#   1. The uploaded weights must match the hashes pinned in scripts/carc/final_expected.json,
#      or the job stops before any TPU work.
#   2. The weights are also exported on the TPU backend (as the 2026-11-19 width sweep did) and
#      compared with the shared files: hashes and largest difference, recorded, not required.
#   3. JAX, fp32, widths 1/2/4/8 at "highest", "high" and default matmul precision, batch sizes
#      250/1,000/2,000/10,000, 2 warm-up calls, 10 timed rounds (the A100 job's Stage 3 settings).
#   4. Compiled PyTorch, widths 2/4/8, "highest" then "high" then default (a later "highest" run
#      once reused a default-precision program, so default goes last), same batches and rounds.
# Every step is its own process with clean compile caches, capped at 10 minutes; a failed step is
# logged in results/step_log.tsv and the next one runs. Packs results/ into
# width_validation_results.tar.gz.
# Usage (on the VM, next to repo.tar.gz from `git archive` and final-weights.tar.gz from
# scripts/carc/package_final.sh): tpu_width_validation.sh <commit>
set -uo pipefail
PY="$TPU_AGENT_SUITE_PYTHON"
RES="$PWD/results"
mkdir -p "$RES"
rm -rf repo && mkdir repo && tar -xzf repo.tar.gz -C repo && cd repo
"$PY" -m pip install -q -e . --no-deps
echo "${1:?pass the commit the tarball was built from}" > "$RES/commit.txt"
mkdir -p weights && tar -xzf ../final-weights.tar.gz -C weights

# Environment record
{ date -u; uname -a; "$PY" --version; "$PY" -m pip freeze; } > "$RES/environment.txt" 2>&1
"$PY" -c "import jax; print(jax.devices())" >> "$RES/environment.txt" 2>&1

# 1. Shared weights (critical)
"$PY" - > "$RES/weights_check.txt" 2>&1 <<'EOF' || { cat "$RES/weights_check.txt"; echo "shared weights do not match; stopping"; cd .. && tar -czf width_validation_results.tar.gz results; exit 1; }
import hashlib, json, sys
from pathlib import Path
want = json.loads(Path("scripts/carc/final_expected.json").read_text())["repo_files"]
bad = 0
for name in ("weights/brain_cnn_seed0.npz", "weights/width2.npz", "weights/width4.npz", "weights/width8.npz"):
    got = hashlib.sha256(Path(name).read_bytes()).hexdigest()
    ok = got == want[name]
    bad += not ok
    print(("ok  " if ok else "FAIL"), name, got)
sys.exit(1 if bad else 0)
EOF
cat "$RES/weights_check.txt"

LOG="$RES/step_log.tsv"; printf 'step\texit\tseconds\n' > "$LOG"
step() {  # step <name> <args to python -m mri_tpu_bench...>
  local name=$1; shift
  echo "=== $(date -u +%H:%M:%S) $name"
  rm -rf /dev/shm/torch_tpu_cache
  local t0=$SECONDS rc
  (
    export TORCHINDUCTOR_CACHE_DIR; TORCHINDUCTOR_CACHE_DIR=$(mktemp -d)
    export TORCHINDUCTOR_FX_GRAPH_CACHE=0 TORCHINDUCTOR_AUTOGRAD_CACHE=0
    export TORCH_TPU_TIER2_COMPILATION_CACHE=disabled
    timeout 600 "$PY" -m mri_tpu_bench "$@" 2>&1 | grep -vE '^I0000|^W0000|^WARNING: All log' | tail -12
    rc=${PIPESTATUS[0]}
    rm -rf "$TORCHINDUCTOR_CACHE_DIR"
    exit "$rc"
  )
  rc=$?; echo "=== exit $rc"
  printf '%s\t%s\t%s\n' "$name" "$rc" "$((SECONDS - t0))" >> "$LOG"
}
BS="--batch-sizes 250 1000 2000 10000 --repeats 10 --warmup 2 --dtypes fp32"
wfile() { if [ "$1" = 1 ]; then echo weights/brain_cnn_seed0.npz; else echo "weights/width$1.npz"; fi; }

# 2. Weights exported on the TPU backend, compared with the shared files (recorded only)
mkdir -p "$RES/weights_tpu"
for w in 2 4 8; do step "export-tpu-w$w" export-weights --width "$w" --out "$RES/weights_tpu/width$w.npz"; done
"$PY" scripts/carc/final_checks.py weights-compare --a "$RES/weights_tpu" --b weights \
  --out "$RES/weights_tpu" > /dev/null 2>&1; echo "weights-compare exit $?"

# 3. JAX
for w in 1 2 4 8; do
  for prec in highest high default; do
    step "jax-w$w-$prec" bench --framework jax --device tpu --weights "$(wfile $w)" $BS \
      --matmul-precision "$prec" --out "$RES/jax/w$w"
  done
done

# 4. Compiled PyTorch
for w in 2 4 8; do
  for prec in highest high default; do
    step "torch-w$w-$prec" bench --framework torch --device tpu --mode compile \
      --weights "$(wfile $w)" $BS --matmul-precision "$prec" --out "$RES/torch/w$w"
  done
done

cd .. && tar -czf width_validation_results.tar.gz results \
  && echo "packed $(du -h width_validation_results.tar.gz | cut -f1)"
