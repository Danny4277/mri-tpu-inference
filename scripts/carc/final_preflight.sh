#!/usr/bin/env bash
# USC CARC Discovery LOGIN node: stage and check the final job's workspace. Run it from the new
# workspace, next to the two uploaded tarballs:
#   cd ~/mri_bench/final-<commit> && bash final_preflight.sh [<allocation>]
# It reads, but never changes, ~/mri_bench/repo/data and ~/mri_bench/scans (earlier runs), and
# writes only inside this workspace. Every result goes to preflight/; the summary is printed and
# kept in preflight/summary.txt. With an allocation it also runs `sbatch --test-only` for each
# resource profile (validates the request; submits nothing).
set -uo pipefail
WS=$(pwd)
ACCOUNT=${1:-}
PY=${FINAL_PY:-$HOME/mri_bench/venv/bin/python3}
OLD=$HOME/mri_bench
OUT=$WS/preflight
chmod 700 "$WS"  # as ~/mri_bench: other users of the allocation cannot read it
mkdir -p "$OUT"
SUMMARY=$OUT/summary.txt; : > "$SUMMARY"
FAILS=0
ok()   { echo "ok    $*" | tee -a "$SUMMARY"; }
fail() { echo "FAIL  $*" | tee -a "$SUMMARY"; FAILS=$((FAILS + 1)); }
info() { echo "info  $*" | tee -a "$SUMMARY"; }
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# 1. Unpack this workspace (refuses to touch an existing repo/ unless it is the same snapshot)
[ -f final-repo.tar.gz ] && [ -f final-weights.tar.gz ] || { fail "tarballs missing in $WS"; exit 1; }
if [ -d repo ]; then
  info "repo/ already unpacked (commit $(cat repo/.commit 2>/dev/null))"
else
  mkdir repo && tar -xzf final-repo.tar.gz -C repo && ok "unpacked repo (commit $(cat repo/.commit))"
fi
mkdir -p repo/weights && tar -xzf final-weights.tar.gz -C repo/weights && ok "unpacked shared weights"
[ -e run ] && fail "run/ exists: this workspace already ran a job"

# 2. Data: copied from the earlier workspace (read only), checksums verified in step 4
mkdir -p repo/data/bundles scans
[ -f repo/data/ds114_sub009_highres.nii ] || cp "$OLD/repo/data/ds114_sub009_highres.nii" repo/data/ \
  || fail "pilot scan not found in $OLD/repo/data"
[ -d repo/data/bundles/wholeBrainSeg_Large_UNEST_segmentation ] \
  || cp -r "$OLD/repo/data/bundles/wholeBrainSeg_Large_UNEST_segmentation" repo/data/bundles/ \
  || fail "UNesT bundle not found in $OLD/repo/data/bundles"
for f in "$OLD"/scans/*.nii.gz; do [ -f "scans/$(basename "$f")" ] || cp "$f" scans/; done
(cd scans && sha256sum -c ../repo/scripts/cloud/ds000114_scans.sha256 >"$OUT/scans.sha256.txt" 2>&1) \
  && ok "ds000114 scan checksums" || fail "ds000114 scan checksums ($OUT/scans.sha256.txt)"

# 3. Python environment, compiler, import path
[ -x "$PY" ] || { fail "no Python at $PY"; exit 1; }
module load gcc 2>/dev/null || true
export PYTHONPATH="$WS/repo/src${PYTHONPATH:+:$PYTHONPATH}"
cd repo
"$PY" -m pip show jax-cuda12-plugin jax-cuda12-pjrt >"$OUT/jax-cuda-plugin.txt" 2>&1 \
  && ok "JAX CUDA plugin installed" || fail "JAX CUDA plugin missing ($OUT/jax-cuda-plugin.txt)"

# 4. Checksums (pilot scan, bundle, weights), pinned versions, Python.h, gcc, import path
"$PY" scripts/carc/final_checks.py verify --repo "$WS/repo" --scans "$WS/scans" \
  --out "$OUT/verify" >"$OUT/verify.txt" 2>&1 \
  && ok "final_checks verify (checksums, versions, Python.h, gcc, import path)" \
  || fail "final_checks verify: $(grep FAIL "$OUT/verify.txt" | head -5 | tr '\n' ';')"

# 5. Every manifest command parses with its script's own argument parser; named files exist
"$PY" scripts/carc/final_checks.py validate-manifest --repo "$WS/repo" --check-paths \
  >"$OUT/validate.txt" 2>&1 && ok "manifest: $(tail -1 "$OUT/validate.txt")" \
  || fail "manifest validation ($OUT/validate.txt)"

# 6. Dry run of the whole job (prints every command; runs nothing)
"$PY" scripts/carc/final_driver.py run --manifest scripts/carc/final_manifest.json \
  --workspace "$OUT/dryrun" --profile primary --repo "$WS/repo" --scans "$WS/scans" \
  --python "$PY" --time-left-s 10800 --reserved-mem-gb 64 --dry-run >"$OUT/dryrun.txt" 2>&1 \
  && ok "driver dry run ($(grep -c '^\[dry-run\]' "$OUT/dryrun.txt") commands)" \
  || fail "driver dry run ($OUT/dryrun.txt)"
cd "$WS"

# 7. Profilers (decided again inside the job; this is for planning only)
{ module load cuda >/dev/null 2>&1; echo "nsys: $(command -v nsys || echo none)";
  echo "ncu: $(command -v ncu || echo none)"; module list 2>&1; } >"$OUT/profilers.txt" 2>&1
info "$(head -2 "$OUT/profilers.txt" | tr '\n' ' ') (counter permission is tested in the job)"

# 8. Allocation, storage, GPU nodes, queue
{ echo "## myaccount"; myaccount 2>&1; echo "## myquota"; myquota 2>&1;
  echo "## df"; df -h "$HOME" "$WS" 2>&1;
  echo "## a100 nodes (gpu partition)"; sinfo -p gpu -N -o "%N %G %c %m %f %T" 2>&1 | grep -i a100;
  echo "## my jobs"; squeue -u "$USER" 2>&1; } >"$OUT/allocation.txt"
info "allocation, quota, nodes and queue: $OUT/allocation.txt (check the SU balance there)"
info "workspace size: $(du -sh "$WS" | cut -f1); free in home: $(df -h "$HOME" | awk 'NR==2{print $4}')"

# 9. Scheduler test for each profile (validates the request; submits nothing)
if [ -n "$ACCOUNT" ]; then
  for p in "primary 64G 03:00:00" "reduced 32G 03:00:00" "essential 32G 02:00:00"; do
    set -- $p
    sbatch --test-only -A "$ACCOUNT" --mem="$2" --time="$3" --export=ALL,FINAL_PROFILE="$1" \
      repo/scripts/carc/final_job.sbatch >"$OUT/test-only-$1.txt" 2>&1 \
      && ok "sbatch --test-only $1: $(tail -1 "$OUT/test-only-$1.txt")" \
      || fail "sbatch --test-only $1 ($OUT/test-only-$1.txt)"
  done
else
  info "no allocation given: skipped sbatch --test-only"
fi

echo "---- $FAILS failure(s); summary in $SUMMARY" | tee -a "$SUMMARY"
[ "$FAILS" -eq 0 ]
