"""Numerical comparison of model outputs (framework-agnostic)."""

from __future__ import annotations

import numpy as np


def compare_outputs(
    candidate: np.ndarray,
    reference: np.ndarray,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    patch_threshold: float = 1e-3,
) -> dict[str, float]:
    """Summarise how far ``candidate`` is from ``reference``.

    Both arrays are (num_patches, features). Differences are computed in float64.
    """
    candidate = np.asarray(candidate, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if candidate.shape != reference.shape:
        raise ValueError(f"shape mismatch: {candidate.shape} vs {reference.shape}")

    abs_diff = np.abs(candidate - reference)
    rel_diff = abs_diff / np.maximum(np.abs(reference), 1e-6)
    per_patch_max = abs_diff.max(axis=1)
    within = np.isclose(candidate, reference, rtol=rtol, atol=atol)

    return {
        "max_abs_diff": float(abs_diff.max()),
        "mean_abs_diff": float(abs_diff.mean()),
        "median_abs_diff": float(np.median(abs_diff)),
        "p99_abs_diff": float(np.percentile(abs_diff, 99)),
        "p999_abs_diff": float(np.percentile(abs_diff, 99.9)),
        "max_rel_diff": float(rel_diff.max()),
        "pct_within_tol": float(within.mean() * 100.0),
        "num_outside_tol": int((~within).sum()),
        "num_exact_equal": int((candidate == reference).sum()),
        "patches_over_threshold": int((per_patch_max > patch_threshold).sum()),
        "rtol": rtol,
        "atol": atol,
        "patch_threshold": patch_threshold,
    }
