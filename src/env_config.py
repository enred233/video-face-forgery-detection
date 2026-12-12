"""Environment path configuration isolating large caches outside OneDrive & C:."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def is_colab_runtime() -> bool:
    """Return True when running inside a Linux Colab VM (/content)."""
    return os.name != "nt" and Path("/content").is_dir()


def get_cache_root() -> Path:
    """Return non-OneDrive cache root for large weights, datasets, and .npz caches."""
    override = os.environ.get("FACEGUARD_CACHE_DIR")
    if override:
        return Path(override)
    if is_colab_runtime():
        return Path("/content/cache")
    if os.name == "nt" and Path("D:/").exists():
        return Path("D:/dl_track_cache")
    return Path.home() / ".cache" / "faceguard"


def configure_environment() -> dict[str, str]:
    """Ensure HF_HOME, TORCH_HOME, PIP_CACHE_DIR, and FACEGUARD_CACHE_DIR are set."""
    if is_colab_runtime():
        defaults = {
            "FACEGUARD_CACHE_DIR": "/content/cache",
            "HF_HOME": "/content/cache/hf_cache",
            "TORCH_HOME": "/content/cache/torch_cache",
            "PIP_CACHE_DIR": "/content/cache/pip_cache",
        }
    elif os.name == "nt" and Path("D:/").exists():
        defaults = {
            "FACEGUARD_CACHE_DIR": "D:/dl_track_cache",
            "HF_HOME": "D:/hf_cache",
            "TORCH_HOME": "D:/torch_cache",
            "PIP_CACHE_DIR": "D:/pip_cache",
        }
    else:
        base = str(Path.home() / ".cache" / "faceguard")
        defaults = {
            "FACEGUARD_CACHE_DIR": base,
            "HF_HOME": f"{base}/hf_cache",
            "TORCH_HOME": f"{base}/torch_cache",
            "PIP_CACHE_DIR": f"{base}/pip_cache",
        }

    applied = {}
    for k, v in defaults.items():
        os.environ.setdefault(k, v)
        Path(os.environ[k]).mkdir(parents=True, exist_ok=True)
        applied[k] = os.environ[k]
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    return applied
