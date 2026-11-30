#!/usr/bin/env bash
# Architecture pilot on a Cloud TPU v6e-1: network-only time per 96^3 window and error against
# CPU fp32 for SegResNet, SwinUNETR (feature size 12/24/48), UNETR and UNesT, all 1 -> 133
# channels, via scripts/arch_pilot.py. Per model: fp32 at "highest", "high" and default, then
# bf16. Each step is its own process with clean compile caches (own empty TORCHINDUCTOR_CACHE_DIR,
# PyTorch FX graph and AOTAutograd caches off, torch_tpu's shared-memory tier off): PyTorch's
# on-disk cache reuses programs across precisions (results/exp2-stitch-precision-20261126-459e320/).
# Each step is capped at 15 minutes; a failure is logged and the next one runs.
# Input next to the recipe: repo.tar.gz (git archive). Usage: tpu_arch_pilot.sh <commit>
set -uo pipefail
PY="$TPU_AGENT_SUITE_PYTHON"
OUT="$PWD/results/arch_pilot"
mkdir -p "$OUT"
rm -rf repo && mkdir repo && tar -xzf repo.tar.gz -C repo
cd repo
"$PY" -m pip install -q -e . --no-deps
"$PY" -m pip install -q "einops>=0.8"
echo "${1:?pass the commit the tarball was built from}" > "$OUT/../commit.txt"
"$PY" -c "import importlib.metadata as m; [print(p, m.version(p)) for p in ['torch','torch_tpu','monai','libtpu','einops']]" | tee "$OUT/../versions.txt"
"$PY" -c "from mri_tpu_bench import data, seg; data.fetch_default_scan(); seg.fetch_bundle()" > /dev/null 2>&1
LOG="$OUT/../step_log.tsv"; printf 'model\tprecision\tdtype\texit\tseconds\n' > "$LOG"
step() {  # step <model> <precision> <dtype>
  echo "=== $(date -u +%H:%M:%S) $1 $2 $3"
  rm -rf /dev/shm/torch_tpu_cache
  local t0=$SECONDS rc
  (
    export TORCHINDUCTOR_CACHE_DIR; TORCHINDUCTOR_CACHE_DIR=$(mktemp -d)
    export TORCHINDUCTOR_FX_GRAPH_CACHE=0 TORCHINDUCTOR_AUTOGRAD_CACHE=0
    export TORCH_TPU_TIER2_COMPILATION_CACHE=disabled
    timeout 900 "$PY" scripts/arch_pilot.py --model "$1" --precision "$2" --dtype "$3" \
      --out "$OUT/$1/$3-$2" 2>&1 | grep -vE '^I0000|^W0000|^WARNING: All log' | tail -3
    rc=${PIPESTATUS[0]}
    rm -rf "$TORCHINDUCTOR_CACHE_DIR"
    exit "$rc"
  )
  rc=$?; echo "=== exit $rc"
  printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$rc" "$((SECONDS - t0))" >> "$LOG"
}
for m in segresnet swinunetr12 swinunetr24 swinunetr48 unetr unest; do
  step "$m" highest fp32
  step "$m" high fp32
  step "$m" default fp32
  step "$m" default bf16
done
cd .. && tar -czf arch_pilot_results.tar.gz results && echo "packed $(du -h arch_pilot_results.tar.gz | cut -f1)"
