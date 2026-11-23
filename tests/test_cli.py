"""End-to-end: export weights -> reference -> bench (JAX + PyTorch on CPU) -> compare."""

import csv
import json

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("torch")
nib = pytest.importorskip("nibabel")

from mri_tpu_bench.cli import main  # noqa: E402


def test_full_cli_flow(tmp_path, small_volume):
    scan = tmp_path / "scan.nii"
    nib.save(nib.Nifti1Image(small_volume, np.eye(4)), scan)
    weights = tmp_path / "w.npz"
    ref = tmp_path / "ref.npy"
    results = tmp_path / "results"
    common = ["--scan", str(scan), "--weights", str(weights), "--num-patches", "16"]

    main(["export-weights", "--out", str(weights)])
    main(["reference", *common, "--out", str(ref)])
    bench = [
        *common,
        "--batch-sizes",
        "8",
        "16",
        "--repeats",
        "2",
        "--warmup",
        "1",
        "--out",
        str(results),
    ]
    main(["bench", "--framework", "jax", "--device", "cpu", *bench])
    main(["bench", "--framework", "torch", "--device", "cpu", "--mode", "eager", *bench])

    runs = sorted(results.iterdir())
    assert len(runs) == 2
    for run in runs:
        rows = [json.loads(line) for line in (run / "summary.jsonl").read_text().splitlines()]
        assert [r["name"] for r in rows] == ["bs8-fp32", "bs16-fp32"]
        assert all(len(r["run_times_ms"]) == 2 for r in rows)
        meta = json.loads((run / "run.json").read_text())
        assert meta["environment"]["packages"]["numpy"]

    out_csv = tmp_path / "numerics.csv"
    main(["compare", "--reference", str(ref), "--results", str(results), "--out", str(out_csv)])
    rows = list(csv.DictReader(out_csv.open()))
    assert len(rows) == 4
    assert all(float(r["max_abs_diff"]) < 1e-4 for r in rows)


def test_jax_rejects_torch_only_mode():
    with pytest.raises(SystemExit):
        main(["bench", "--framework", "jax", "--device", "cpu", "--mode", "eager"])


def test_seg_region_flags_need_compile_mode():
    import pytest as _pytest

    from mri_tpu_bench.cli import main

    with _pytest.raises(SystemExit, match="need --mode compile"):
        main(["seg", "--device", "cpu", "--mode", "eager", "--compile-skip", "decoder5"])


def test_seg_region_flags_are_exclusive(capsys):
    import pytest as _pytest

    from mri_tpu_bench.cli import build_parser

    with _pytest.raises(SystemExit):
        build_parser().parse_args(
            ["seg", "--device", "cpu", "--compile-only", "a", "--compile-skip", "b"]
        )
