#!/usr/bin/env bash
# Experiment 2, stock version on a Cloud TPU v6e-1: the MONAI bundle's own inference config with
# only the device switched to TPU (scripts/stock_bundle.py), eager and then torch.compile, on the
# pilot scan run 4 times (the first includes compilation). Each mode is its own process, capped
# at 30 minutes; a failure is logged and the next mode runs.
# Usage (on the VM, next to repo.tar.gz from `git archive`): tpu_stock_bundle.sh <commit>
set -uo pipefail
PY="$TPU_AGENT_SUITE_PYTHON"
OUT="$PWD/results/stock"
mkdir -p "$OUT"
rm -rf repo && mkdir repo && tar -xzf repo.tar.gz -C repo && cd repo
"$PY" -m pip install -q -e . --no-deps
"$PY" -m pip install -q "pytorch-ignite>=0.4.11"   # MONAI's evaluator engine
echo "${1:?pass the commit the tarball was built from}" > "$OUT/../commit.txt"
"$PY" -c "import importlib.metadata as m; [print(p, m.version(p)) for p in ['torch','torch_tpu','monai','pytorch-ignite']]" | tee "$OUT/../versions.txt"
SCAN=$("$PY" -c "from mri_tpu_bench import data; print(data.fetch_default_scan().resolve())" | tail -n 1)
BUNDLE=$("$PY" -c "from mri_tpu_bench import seg; print(seg.fetch_bundle().resolve())" | tail -n 1)
LOG="$OUT/../step_log.tsv"; printf 'mode\texit\n' > "$LOG"
for mode in eager compile; do
  flag=""; [ "$mode" = compile ] && flag="--compile"
  echo "=== $(date -u +%H:%M:%S) stock $mode"
  timeout 1800 "$PY" scripts/stock_bundle.py --bundle "$BUNDLE" --scan "$SCAN" --copies 4 \
    --out "$OUT/$mode" $flag 2>&1 | grep -vE '^I0000|^W0000|^WARNING: All log' | tail -25
  rc=${PIPESTATUS[0]}; echo "=== exit $rc"; printf '%s\t%s\n' "$mode" "$rc" >> "$LOG"
  rm -rf "$OUT/$mode/dataset"
  find "$OUT/$mode/eval" -type f ! -name '*copy0*' -delete 2>/dev/null  # keep one label map
done
cd .. && tar -czf stock_results.tar.gz results && echo "packed $(du -h stock_results.tar.gz | cut -f1)"
