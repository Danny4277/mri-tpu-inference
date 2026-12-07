#!/usr/bin/env bash
# Local (Mac): build the final job's upload from a clean checkout of the commit to run.
#   bash scripts/carc/package_final.sh [<output dir>]
# Writes <output dir>/final-<commit>/{final-repo.tar.gz, final-weights.tar.gz,
# final_preflight.sh, SHA256SUMS}. The shared weights are exported on the CPU and must match
# the hashes pinned in scripts/carc/final_expected.json, or nothing is written.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "commit your changes first"; exit 1; }
COMMIT=$(git rev-parse --short=7 HEAD)
DEST=${1:-../tpu-work/carc_upload}/final-$COMMIT
PY=${PY:-.venv/bin/python}
[ -e "$DEST" ] && { echo "$DEST exists; remove it or pick another directory"; exit 1; }
mkdir -p "$DEST"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

git archive --format=tar -o "$TMP/repo.tar" HEAD
git rev-parse HEAD > "$TMP/.commit"
tar -rf "$TMP/repo.tar" -C "$TMP" .commit
gzip -9 -c "$TMP/repo.tar" > "$DEST/final-repo.tar.gz"

mkdir "$TMP/w"
for w in 2 4 8; do
  JAX_PLATFORMS=cpu "$PY" -m mri_tpu_bench export-weights --width "$w" --out "$TMP/w/width$w.npz" >/dev/null
done
"$PY" - "$TMP/w" <<'EOF'
import hashlib, json, sys
from pathlib import Path
want = json.loads(Path("scripts/carc/final_expected.json").read_text())["repo_files"]
for w in (2, 4, 8):
    got = hashlib.sha256((Path(sys.argv[1]) / f"width{w}.npz").read_bytes()).hexdigest()
    if got != want[f"weights/width{w}.npz"]:
        sys.exit(f"width{w}.npz hash {got} does not match final_expected.json")
print("shared weights match final_expected.json")
EOF
tar -czf "$DEST/final-weights.tar.gz" -C "$TMP/w" width2.npz width4.npz width8.npz
cp scripts/carc/final_preflight.sh "$DEST/"
(cd "$DEST" && shasum -a 256 final-repo.tar.gz final-weights.tar.gz final_preflight.sh > SHA256SUMS)
echo "upload directory: $DEST (commit $(cat "$TMP/.commit"))"
ls -la "$DEST"
