import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")

from mri_tpu_bench import arch  # noqa: E402


def test_flop_split_sorts_ops_by_kind():
    aten = torch.ops.aten
    split = arch.flop_split({aten.convolution: 3e9, aten.bmm: 1e9, aten.mm: 0.5e9})
    assert split["conv_gflops"] == 3.0
    assert split["matmul_gflops"] == 1.5
    assert split["total_gflops"] == 4.5
    assert split["matmul_share"] == pytest.approx(1.5 / 4.5, abs=1e-4)


def test_count_flops_sees_conv_and_linear():
    net = torch.nn.Conv3d(1, 8, 3, padding=1)  # 2 * 8 * 27 * 32^3 = 14 MFLOPs
    y, split = arch.count_flops(net, torch.zeros(1, 1, 32, 32, 32))
    assert y.shape == (1, 8, 32, 32, 32)
    assert split["conv_gflops"] > 0 and split["matmul_gflops"] == 0
    lin = torch.nn.Linear(8, 8)
    _, split = arch.count_flops(lin, torch.zeros(2, 8))
    assert split["matmul_share"] == 1.0


def test_compare_logits():
    ref = torch.zeros(1, 3, 2, 2, 2)
    ref[:, 0] = 1.0
    pred = ref.clone()
    assert arch.compare_logits(pred, ref)["rel_l2"] == 0
    pred[0, 2, 0, 0, 0] = 2.0  # one voxel's label flips to class 2
    e = arch.compare_logits(pred, ref)
    assert e["voxels_label_differs"] == 1
    assert e["pct_label_differs"] == pytest.approx(100 / 8)
    assert e["max_abs"] == 2.0


def test_window_starts_are_valid_positions():
    shape = (120, 100, 130)
    starts = arch.window_starts(shape, 3)
    assert len(starts) == 3 and len(set(starts)) == 3
    for s in starts:
        assert all(0 <= a <= n - r for a, n, r in zip(s, shape, arch.ROI, strict=True))


@pytest.mark.parametrize("name", ["segresnet", "swinunetr12"])
def test_build_gives_133_channels(name):
    pytest.importorskip("einops")
    net = arch.build(name)
    with torch.no_grad():
        y = net(torch.zeros(1, 1, 64, 64, 64))
    assert y.shape == (1, arch.OUT_CHANNELS, 64, 64, 64)


def test_build_is_deterministic():
    a = arch.build("segresnet")
    b = arch.build("segresnet")
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))


def test_build_rejects_unknown():
    with pytest.raises(ValueError):
        arch.build("resnet")
