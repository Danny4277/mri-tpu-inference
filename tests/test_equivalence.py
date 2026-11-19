"""The JAX and PyTorch models must compute the same function from the same weights."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
torch = pytest.importorskip("torch")

from mri_tpu_bench.data import extract_patches  # noqa: E402
from mri_tpu_bench.jax_model import init_flat_weights, make_pipeline  # noqa: E402
from mri_tpu_bench.torch_model import (  # noqa: E402
    PatchModel,
    TorchPipeline,
    build_model,
    gather_patches,
    same_padding,
)
from mri_tpu_bench.weights import (  # noqa: E402
    filters_from_weights,
    flat_to_flax_params,
    flax_params_to_flat,
    load_weights,
    save_weights,
)


@pytest.fixture(scope="module")
def weights():
    return init_flat_weights(seed=0)


def test_same_padding_matches_xla():
    assert same_padding(32) == (0, 1)
    assert same_padding(16) == (0, 1)
    assert same_padding(8) == (0, 1)
    assert same_padding(7) == (1, 1)


def test_weights_roundtrip(tmp_path, weights):
    path = tmp_path / "w.npz"
    save_weights(path, weights)
    loaded = load_weights(path)
    assert loaded.keys() == weights.keys()
    for k in weights:
        np.testing.assert_array_equal(loaded[k], weights[k])
    assert flax_params_to_flat(flat_to_flax_params(weights)).keys() == weights.keys()


def test_param_count_matches_notebook(weights):
    assert sum(v.size for v in weights.values()) == 74_048


def test_torch_gather_matches_numpy(small_volume, small_coords):
    got = gather_patches(
        torch.from_numpy(small_volume), torch.from_numpy(small_coords.astype(np.int64)), 32
    ).numpy()
    np.testing.assert_array_equal(got, extract_patches(small_volume, small_coords))


def test_flax_and_torch_outputs_match(small_volume, small_coords, weights):
    jax_out = np.asarray(make_pipeline(small_volume, weights)(small_coords))
    torch_out = TorchPipeline(small_volume, small_coords, weights)()
    assert jax_out.shape == torch_out.shape == (len(small_coords), 64)
    np.testing.assert_allclose(torch_out, jax_out, rtol=1e-4, atol=1e-5)


def test_chunked_matches_full_on_cpu(small_volume, small_coords, weights):
    full = np.asarray(make_pipeline(small_volume, weights)(small_coords))
    chunked = np.asarray(make_pipeline(small_volume, weights, batch_size=8)(small_coords))
    torch_chunked = TorchPipeline(small_volume, small_coords, weights, batch_size=8)()
    np.testing.assert_allclose(chunked, full, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(torch_chunked, full, rtol=1e-4, atol=1e-5)


def test_float64_reference_close_to_float32(small_volume, small_coords, weights):
    patches = torch.from_numpy(extract_patches(small_volume, small_coords))
    with torch.inference_mode():
        out64 = build_model(weights, dtype=torch.float64)(patches.double()).numpy()
        out32 = build_model(weights)(patches).numpy()
    np.testing.assert_allclose(out32, out64, rtol=1e-4, atol=1e-5)


def test_batch_size_must_divide(small_volume, small_coords, weights):
    with pytest.raises(ValueError):
        TorchPipeline(small_volume, small_coords, weights, batch_size=7)


def test_patch_model_matches_cast_volume_then_gather(small_volume, small_coords, weights):
    """Casting each patch after extraction equals JAX's cast-the-volume-first, bit for bit."""
    model = build_model(weights, dtype=torch.bfloat16)
    coords = torch.from_numpy(small_coords.astype(np.int64))
    vol = torch.from_numpy(small_volume)
    with torch.inference_mode():
        expected = model(gather_patches(vol.to(torch.bfloat16), coords, 32))
        got = PatchModel(model, vol, 32)(coords)
    assert torch.equal(got, expected)


def test_pipeline_keeps_volume_float32(small_volume, small_coords, weights):
    pipe = TorchPipeline(small_volume, small_coords, weights, dtype=torch.bfloat16)
    assert pipe.model.volume.dtype == torch.float32
    assert pipe().shape == (len(small_coords), 64)


def test_compiled_pipeline_matches_eager(small_volume, small_coords, weights):
    # aot_eager traces extraction and the CNN as one graph through Dynamo and AOTAutograd
    # without a C++ build, so the test runs anywhere.
    eager = TorchPipeline(small_volume, small_coords, weights, batch_size=8)()
    compiled = TorchPipeline(
        small_volume, small_coords, weights, batch_size=8, compile_backend="aot_eager"
    )()
    np.testing.assert_allclose(compiled, eager, rtol=1e-4, atol=1e-5)


def test_static_compiled_pipeline_matches_eager(small_volume, small_coords, weights):
    eager = TorchPipeline(small_volume, small_coords, weights, batch_size=8)()
    static = TorchPipeline(
        small_volume,
        small_coords,
        weights,
        batch_size=8,
        compile_backend="aot_eager",
        compile_dynamic=False,
    )()
    np.testing.assert_allclose(static, eager, rtol=1e-4, atol=1e-5)


def test_many_compiled_pipelines_all_compile(small_volume, small_coords, weights):
    """A sweep builds more compiled pipelines than Dynamo's default recompile limit (8);
    every one must still get its own graph rather than silently running eagerly."""
    import torch._dynamo
    from torch._dynamo.utils import counters

    from mri_tpu_bench.torch_model import configure_dynamo

    torch._dynamo.reset()
    counters.clear()
    configure_dynamo()
    sizes = range(1, 11)  # 10 shapes, more than the default limit
    for bs in sizes:
        TorchPipeline(
            small_volume,
            small_coords[:bs],
            weights,
            batch_size=bs,
            compile_backend="aot_eager",
            compile_dynamic=False,
        )()
    assert counters["stats"]["unique_graphs"] >= len(sizes)
    assert not counters.get("recompile_limit_hit") and not counters.get("cache_size_limit_hit")


def test_chunks_are_independent_tensors(small_volume, small_coords, weights):
    """TorchTPU Dynamo guards on storage offset; slices of one tensor recompile per chunk."""
    pipe = TorchPipeline(small_volume, small_coords, weights, batch_size=8)
    assert len(pipe.chunks) == 3
    assert all(c.storage_offset() == 0 for c in pipe.chunks)
    assert len({c.untyped_storage().data_ptr() for c in pipe.chunks}) == 3


def test_configure_cuda_highest_turns_off_conv_tf32():
    import torch

    from mri_tpu_bench.torch_model import configure_cuda

    saved = torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = True
        assert configure_cuda("default")["cudnn_tf32"] is True
        flags = configure_cuda("highest")
        assert flags["cudnn_tf32"] is False and flags["cudnn_benchmark"] is True
    finally:
        torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32 = saved


@pytest.mark.parametrize("width", [2, 4])
def test_wider_model_matches_across_frameworks(small_volume, small_coords, width):
    wide = init_flat_weights(seed=0, width=width)
    assert filters_from_weights(wide) == (16 * width, 32 * width, 64 * width)
    jax_out = np.asarray(make_pipeline(small_volume, wide)(small_coords))
    torch_out = TorchPipeline(small_volume, small_coords, wide)()
    assert jax_out.shape == torch_out.shape == (len(small_coords), 64)
    np.testing.assert_allclose(torch_out, jax_out, rtol=1e-4, atol=1e-5)


def test_width_one_is_the_original_model(weights):
    same = init_flat_weights(seed=0, width=1)
    for k in weights:
        np.testing.assert_array_equal(same[k], weights[k])


def test_profile_dir_writes_trace(tmp_path, small_volume, small_coords, weights):
    from mri_tpu_bench.cli import _profile_jax
    from mri_tpu_bench.timing import Candidate

    fn = make_pipeline(small_volume, weights)
    cand = Candidate("bs-all-fp32", lambda: np.asarray(fn(small_coords)))
    _profile_jax([cand], tmp_path)
    assert any((tmp_path / "bs-all-fp32").rglob("*.xplane.pb"))


@pytest.mark.parametrize("gather", ["index", "rows", "planes", "block"])
@pytest.mark.parametrize("batch_size", [None, 8])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_batched_gather_matches_slice(
    small_volume, small_coords, weights, gather, batch_size, dtype
):
    dt = getattr(jax.numpy, dtype)
    kw = dict(batch_size=batch_size, dtype=dt)
    ref = np.asarray(make_pipeline(small_volume, weights, **kw)(small_coords))
    got = np.asarray(make_pipeline(small_volume, weights, gather=gather, **kw)(small_coords))
    assert got.shape == ref.shape == (len(small_coords), 64)
    tol = 1e-6 if dtype == "float32" else 1e-2
    np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("gather", ["index", "rows", "planes", "block"])
def test_batched_gather_patches_are_bit_identical(small_volume, small_coords, gather):
    import jax.numpy as jnp

    from mri_tpu_bench.jax_model import gather_patches

    got = gather_patches(jnp.asarray(small_volume), jnp.asarray(small_coords), 32, gather)
    np.testing.assert_array_equal(np.asarray(got), extract_patches(small_volume, small_coords))


def test_index_gather_rejects_uneven_batches(small_volume, small_coords, weights):
    fn = make_pipeline(small_volume, weights, batch_size=7, gather="index")
    with pytest.raises(ValueError, match="must divide"):
        fn(small_coords)
