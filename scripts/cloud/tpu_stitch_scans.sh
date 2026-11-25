#!/usr/bin/env bash
# Experiment 2 on a Cloud TPU v6e-1: the stitching fix (MONAI buffer_steps=1) with bf16, and on
# five more scans (OpenNeuro ds000114 sub-01..05, ses-test), via scripts/stitch_test.py.
# Compiled whole network, 1 window per batch; 1 warm-up and 3 timed volumes per process.
#   pilot:       MONAI default and buffer_steps=1, both bf16 (fp32 is in exp2-stitch-20261125)
#   sub-01..05:  MONAI default fp32, buffer_steps=1 fp32, buffer_steps=1 bf16
# Each run is its own process, capped at 20 minutes; a failure is logged and the next one runs.
# Inputs next to the recipe: repo.tar.gz (git archive) and scans.tar.gz (data/ds000114/*.nii.gz).
# Usage: tpu_stitch_scans.sh <commit>
set -uo pipefail
PY="$TPU_AGENT_SUITE_PYTHON"
OUT="$PWD/results/stitch_scans"
mkdir -p "$OUT"
rm -rf repo scans && mkdir repo scans && tar -xzf repo.tar.gz -C repo && tar -xzf scans.tar.gz -C scans
(cd scans && sha256sum -c ../repo/scripts/cloud/ds000114_scans.sha256) || { echo "scan checksum mismatch"; exit 1; }
cd repo
"$PY" -m pip install -q -e . --no-deps
echo "${1:?pass the commit the tarball was built from}" > "$OUT/../commit.txt"
"$PY" -c "import importlib.metadata as m; [print(p, m.version(p)) for p in ['torch','torch_tpu','monai']]" | tee "$OUT/../versions.txt"
"$PY" -c "from mri_tpu_bench import data, seg; data.fetch_default_scan(); seg.fetch_bundle()" > /dev/null 2>&1
LOG="$OUT/../step_log.tsv"; printf 'scan\tvariant\tdtype\texit\n' > "$LOG"
step() {  # step <scan name> <scan path or ""> <variant> <dtype>
  echo "=== $(date -u +%H:%M:%S) $1 $3 $4"
  scan_arg=(); [ -n "$2" ] && scan_arg=(--scan "$2")
  timeout 1200 "$PY" scripts/stitch_test.py --variant "$3" --dtype "$4" --volumes 3 "${scan_arg[@]}" \
    --out "$OUT/$1/$3-$4" 2>&1 | grep -vE '^I0000|^W0000|^WARNING: All log' | tail -4
  rc=${PIPESTATUS[0]}; echo "=== exit $rc"; printf '%s\t%s\t%s\t%s\n' "$1" "$3" "$4" "$rc" >> "$LOG"
}
step pilot "" monai_buf1 bf16
step pilot "" monai bf16
for f in $(ls ../scans/*.nii.gz | sort); do
  sub=$(basename "$f" | cut -d_ -f1)
  step "$sub" "$f" monai_buf1 fp32
  step "$sub" "$f" monai fp32
  step "$sub" "$f" monai_buf1 bf16
done
cd .. && tar -czf stitch_scans_results.tar.gz results && echo "packed $(du -h stitch_scans_results.tar.gz | cut -f1)"
