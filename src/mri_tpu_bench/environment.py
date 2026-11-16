"""Record the software and hardware environment alongside every result."""

from __future__ import annotations

import importlib.metadata
import os
import platform
from datetime import datetime, timezone

PACKAGES = ("numpy", "jax", "jaxlib", "flax", "torch", "torch_tpu", "libtpu", "nibabel")


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def collect(extra: dict | None = None) -> dict:
    env = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "colab": "COLAB_RELEASE_TAG" in os.environ,
        "packages": package_versions(),
        "env_flags": {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("TORCH_TPU_", "NVIDIA_TF32"))
            or k == "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"
        },
    }
    if extra:
        env.update(extra)
    return env
