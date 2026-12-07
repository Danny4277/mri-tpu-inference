"""The committed throughput analysis regenerates byte-for-byte from the committed results."""

import filecmp
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("monai")

ROOT = Path(__file__).resolve().parents[1]
COMMITTED = ROOT / "results" / "throughput-analysis-20261206"


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "throughput_analysis", ROOT / "scripts" / "throughput_analysis.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_regenerates_identically(tmp_path):
    out = _load_script().main(["--out", str(tmp_path)])
    generated = sorted(p.name for p in out.iterdir())
    committed = sorted(p.name for p in COMMITTED.iterdir() if p.name != "README.md")
    assert generated == committed
    _, mismatch, errors = filecmp.cmpfiles(COMMITTED, out, generated, shallow=False)
    assert not mismatch and not errors, f"differs from the committed output: {mismatch + errors}"


def test_every_validation_check_passes():
    rows = (COMMITTED / "validation.csv").read_text().splitlines()[1:]
    assert rows
    assert not [r for r in rows if ",DISCREPANCY," in r]


def test_exp2_windows_computed_per_scan():
    import csv

    rows = list(csv.DictReader((COMMITTED / "exp2_scans.csv").open()))
    shapes = {r["scan"]: (r["shape"], r["windows"]) for r in rows}
    assert shapes["sub-02"] == ("156x256x256", "196")
    assert shapes["pilot"] == ("256x156x256", "196")
