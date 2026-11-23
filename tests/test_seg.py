import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")

from mri_tpu_bench.seg import (  # noqa: E402
    PaddedPredictor,
    SegPipeline,
    compare_labels,
    num_windows,
    preprocess,
)


class TinyNet(torch.nn.Module):
    """Stand-in for UNesT: 1 -> 5 channels, shape preserving."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.conv = torch.nn.Conv3d(1, 5, 3, padding=1)

    def forward(self, x):
        return self.conv(x)


@pytest.fixture
def image():
    rng = np.random.default_rng(0)
    raw = rng.uniform(0, 100, (20, 18, 22)).astype(np.float32)
    raw[:3] = 0  # background, excluded from the normalisation statistics
    return preprocess(raw)


def test_preprocess_zscores_nonzero_voxels(image):
    assert image.shape == (1, 20, 18, 22)
    nz = image[0, 3:]
    assert abs(nz.mean()) < 1e-4 and abs(nz.std() - 1) < 1e-3
    assert np.all(image[0, :3] == 0)


def test_padded_predictor_matches_unpadded():
    net = TinyNet().eval()
    x = torch.randn(3, 1, 8, 8, 8)
    with torch.inference_mode():
        padded = PaddedPredictor(net, sw_batch_size=4, dtype=torch.float32)(x)
        direct = net(x)
    assert padded.shape == direct.shape
    torch.testing.assert_close(padded, direct)


def test_pipeline_label_map_and_static_compile(image):
    eager = SegPipeline(image, TinyNet(), roi=(8, 8, 8), sw_batch_size=5)()
    assert eager.shape == image.shape[1:] and eager.dtype == np.uint8
    import torch._dynamo
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    compiled = SegPipeline(
        image, TinyNet(), roi=(8, 8, 8), sw_batch_size=5, compile_backend="aot_eager"
    )()
    np.testing.assert_array_equal(compiled, eager)
    # The window count is not a multiple of 5, yet padding keeps it to one graph.
    assert num_windows(image.shape[1:], (8, 8, 8)) % 5 != 0
    assert counters["stats"]["unique_graphs"] == 1


def test_compare_labels():
    ref = np.zeros((4, 4, 4), np.uint8)
    ref[:2] = 1
    ref[2:, :2] = 2
    pred = ref.copy()
    pred[0, 0, 0] = 2
    out = compare_labels(pred, ref, num_classes=3)
    assert out["voxels_differing"] == 1 and out["structures"] == 2
    assert out["dice_min"] < 1 and out["dice_mean"] < 1
    assert compare_labels(ref, ref, num_classes=3)["dice_min"] == 1.0


def test_seg_cli_end_to_end(tmp_path, monkeypatch):
    """`mri-bench seg` and `seg-compare` with a tiny stand-in network and volume."""
    import json

    from mri_tpu_bench import cli, seg

    rng = np.random.default_rng(1)
    raw = rng.uniform(0, 100, (20, 18, 22)).astype(np.float32)
    monkeypatch.setattr(seg, "fetch_bundle", lambda root: tmp_path)
    monkeypatch.setattr(seg, "load_unest", lambda bundle: TinyNet().eval())
    monkeypatch.setattr(seg, "load_raw_scan", lambda path: raw)

    def pipe(image, net, **kw):
        kw["roi"] = (8, 8, 8)
        return seg.SegPipeline(image, net, **kw)

    monkeypatch.setattr(cli, "_seg_pipeline", pipe, raising=False)
    out = tmp_path / "res"
    cli.main(
        [
            "seg",
            "--device",
            "cpu",
            "--mode",
            "eager",
            "--repeats",
            "0",
            "--warmup",
            "0",
            "--out",
            str(out / "a"),
        ]
    )
    cli.main(
        [
            "seg",
            "--device",
            "cpu",
            "--mode",
            "eager",
            "--dtypes",
            "fp32",
            "bf16",
            "--repeats",
            "2",
            "--warmup",
            "0",
            "--out",
            str(out / "b"),
        ]
    )
    runs = sorted(out.glob("*/seg-cpu-eager-*"))
    assert len(runs) == 2
    ref = runs[0] / "outputs" / "fp32.npy"
    rows = [json.loads(line) for line in open(runs[1] / "summary.jsonl")]
    assert [r["name"] for r in rows] == ["fp32", "bf16"]
    assert all(r["status"] == "ok" and len(r["run_times_ms"]) == 2 for r in rows)
    csv_path = tmp_path / "agree.csv"
    cli.main(
        ["seg-compare", "--reference", str(ref), "--results", str(out), "--out", str(csv_path)]
    )
    lines = csv_path.read_text().splitlines()
    assert len(lines) == 3  # header + fp32 + bf16 of the second run
    fp32 = next(line for line in lines if ",fp32," in line)
    assert ",fp32,0,0.0," in fp32  # same network and input: identical label map


def test_pipeline_keeps_last_output(image):
    pipe = SegPipeline(image, TinyNet(), roi=(8, 8, 8), sw_batch_size=4)
    assert pipe.last_output is None
    out = pipe()
    assert pipe.last_output is out


class TwoBlockNet(torch.nn.Module):
    """Stand-in with nested blocks, like UNesT's encoders and decoders."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.enc = torch.nn.Sequential(torch.nn.Conv3d(1, 4, 3, padding=1), torch.nn.ReLU())
        self.dec = torch.nn.ModuleDict(
            {"up": torch.nn.Conv3d(4, 4, 1), "out": torch.nn.Conv3d(4, 5, 1)}
        )

    def forward(self, x):
        return self.dec["out"](self.dec["up"](self.enc(x)))


class Marked(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        return self.inner(x)


def _marked_paths(net):
    return sorted(n for n, m in net.named_modules() if isinstance(m, Marked))


def test_compile_regions_skip_descends_into_dotted_paths():
    from mri_tpu_bench.seg import compile_regions

    net = TwoBlockNet()
    done = compile_regions(net, Marked, skip=["dec.up"])
    assert sorted(done) == ["dec.out", "enc"]
    assert _marked_paths(net) == ["dec.out", "enc"]


def test_compile_regions_only_and_validation():
    from mri_tpu_bench.seg import compile_regions

    net = TwoBlockNet()
    assert compile_regions(net, Marked, only=["enc.0"]) == ["enc.0"]
    assert _marked_paths(net) == ["enc.0"]
    net = TwoBlockNet()
    assert sorted(compile_regions(net, Marked, only=["dec"])) == ["dec.out", "dec.up"]
    with pytest.raises(ValueError, match="no submodule"):
        compile_regions(TwoBlockNet(), Marked, only=["nope"])
    with pytest.raises(ValueError, match="exactly one"):
        compile_regions(TwoBlockNet(), Marked)
    with pytest.raises(ValueError, match="exactly one"):
        compile_regions(TwoBlockNet(), Marked, only=["enc"], skip=["dec"])


def test_regional_compile_matches_eager(image):
    import torch._dynamo

    torch._dynamo.reset()
    eager = SegPipeline(image, TwoBlockNet(), roi=(8, 8, 8), sw_batch_size=5)
    regional = SegPipeline(
        image,
        TwoBlockNet(),
        roi=(8, 8, 8),
        sw_batch_size=5,
        compile_backend="eager",
        compile_skip=["dec.up"],
    )
    assert eager.compiled_regions is None
    assert sorted(regional.compiled_regions) == ["dec.out", "enc"]
    np.testing.assert_array_equal(regional(), eager())


def _patch_seg_cli(monkeypatch, tmp_path, net_cls, backend="eager", fail=False):
    from mri_tpu_bench import cli, seg

    raw = np.random.default_rng(1).uniform(0, 100, (12, 10, 14)).astype(np.float32)
    monkeypatch.setattr(seg, "fetch_bundle", lambda root: tmp_path)
    monkeypatch.setattr(seg, "load_unest", lambda bundle: net_cls().eval())
    monkeypatch.setattr(seg, "load_raw_scan", lambda path: raw)

    def pipe(image, net, **kw):
        kw["roi"] = (8, 8, 8)
        if kw.get("compile_backend"):
            kw["compile_backend"] = backend  # keep CI off inductor
        p = seg.SegPipeline(image, net, **kw)
        if fail:

            def boom():
                raise RuntimeError("RESOURCE_EXHAUSTED: simulated out of memory")

            return boom
        return p

    monkeypatch.setattr(cli, "_seg_pipeline", pipe, raising=False)
    return cli


def test_seg_cli_regional_compile_records_regions(monkeypatch, tmp_path):
    cli = _patch_seg_cli(monkeypatch, tmp_path, TwoBlockNet)
    out = tmp_path / "res"
    cli.main(
        [
            "seg",
            "--device",
            "cpu",
            "--mode",
            "compile",
            "--compile-skip",
            "dec.up",
            "--sw-batch-size",
            "2",
            "--repeats",
            "1",
            "--warmup",
            "0",
            "--out",
            str(out),
        ]
    )
    (run,) = out.glob("seg-cpu-compile_regional-sw2-*")
    (row,) = [json.loads(line) for line in open(run / "summary.jsonl")]
    assert row["status"] == "ok"
    assert sorted(row["compiled_regions"]) == ["dec.out", "enc"]
    assert row["eager_regions"] == ["dec.up"]


def test_seg_cli_exits_nonzero_when_a_config_is_skipped(monkeypatch, tmp_path):
    cli = _patch_seg_cli(monkeypatch, tmp_path, TwoBlockNet, fail=True)
    out = tmp_path / "res"
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "seg",
                "--device",
                "cpu",
                "--mode",
                "eager",
                "--repeats",
                "1",
                "--warmup",
                "0",
                "--out",
                str(out),
            ]
        )
    assert exc.value.code == 3
    (run,) = out.glob("seg-cpu-eager-*")
    (row,) = [json.loads(line) for line in open(run / "summary.jsonl")]
    assert row["status"] == "failed" and "simulated" in row["error"]


def test_seg_cli_other_errors_propagate(monkeypatch, tmp_path):
    """A compiler error is not skipped: the process fails, which the probe script relies on."""
    from mri_tpu_bench import seg

    cli = _patch_seg_cli(monkeypatch, tmp_path, TwoBlockNet)
    monkeypatch.setattr(
        seg.SegPipeline,
        "__call__",
        lambda self: (_ for _ in ()).throw(RuntimeError("fusion_emitter check failed")),
    )
    with pytest.raises(RuntimeError, match="fusion_emitter"):
        cli.main(
            [
                "seg",
                "--device",
                "cpu",
                "--mode",
                "eager",
                "--repeats",
                "1",
                "--warmup",
                "0",
                "--out",
                str(tmp_path / "res"),
            ]
        )
