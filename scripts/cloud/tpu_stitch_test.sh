#!/usr/bin/env bash
# Experiment 2 on a Cloud TPU v6e-1: compare sliding-window stitching variants for compiled UNesT
# (fp32, 1 window per batch) on the pilot scan (scripts/stitch_test.py). Each variant is its own
# process, capped at 20 minutes; a failure is logged and the next variant runs.
# Usage (on the VM, next to repo.tar.gz from `git archive`): tpu_stitch_test.sh <commit>
set -uo pipefail
PY="$TPU_AGENT_SUITE_PYTHON"
OUT="$PWD/results/stitch"
mkdir -p "$OUT"
rm -rf repo && mkdir repo && tar -xzf repo.tar.gz -C repo && cd repo
"$PY" -m pip install -q -e . --no-deps
echo "${1:?pass the commit the tarball was built from}" > "$OUT/../commit.txt"
"$PY" -c "import importlib.metadata as m; [print(p, m.version(p)) for p in ['torch','torch_tpu','monai']]" | tee "$OUT/../versions.txt"
"$PY" -c "from mri_tpu_bench import data, seg; data.fetch_default_scan(); seg.fetch_bundle()" > /dev/null 2>&1
LOG="$OUT/../step_log.tsv"; printf 'variant\texit\n' > "$LOG"
for v in compiled_static monai_buf1 monai_buf4 compiled_dynamic monai; do
  echo "=== $(date -u +%H:%M:%S) $v"
  timeout 1200 "$PY" scripts/stitch_test.py --variant "$v" --out "$OUT/$v" 2>&1 \
    | grep -vE '^I0000|^W0000|^WARNING: All log' | tail -15
  rc=${PIPESTATUS[0]}; echo "=== exit $rc"; printf '%s\t%s\n' "$v" "$rc" >> "$LOG"
done
cd .. && tar -czf stitch_results.tar.gz results && echo "packed $(du -h stitch_results.tar.gz | cut -f1)"
