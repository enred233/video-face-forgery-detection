"""Colab GPU bootstrap for FaceGuard V2 Upgrade (DefakerOne2 + GenD-CLIP ViT-L/14 + TrackTempoNet-L/14)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    run(["nvidia-smi"])
    run(["df", "-h", "/content"])
    print("Python:", sys.version, flush=True)

    root = Path("/content/faceguard")
    root.mkdir(parents=True, exist_ok=True)
    run(["tar", "-xzf", "/content/faceguard_v2_code.tar.gz", "-C", str(root)])

    os.environ["PIP_CACHE_DIR"] = "/content/cache/pip_cache"
    # Install/upgrade Transformers >= 5.2.0 (for Qwen3_5ForConditionalGeneration & VideoMetadata), PyAV, Accelerate, ONNXRuntime-GPU
    run([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "--upgrade",
        "transformers>=5.2.0",
        "accelerate>=1.12.0",
        "av",
        "huggingface_hub",
        "onnxruntime-gpu",
        "scikit-learn",
        "gdown",
    ])

    import onnxruntime as ort
    import torch
    import transformers
    from transformers import AutoProcessor, CLIPVisionModel, Qwen3_5ForConditionalGeneration
    from transformers.video_utils import VideoMetadata

    print(
        f"torch={torch.__version__} cuda={torch.cuda.is_available()} "
        f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'} "
        f"bf16={torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False}",
        flush=True,
    )
    print(f"transformers={transformers.__version__}", flush=True)
    print("ort providers:", ort.get_available_providers(), flush=True)
    assert AutoProcessor is not None and Qwen3_5ForConditionalGeneration is not None
    assert CLIPVisionModel is not None and VideoMetadata is not None

    sys.path.insert(0, str(root))
    import src.cascade  # noqa: F401
    import train.cloud_v2_upgrade  # noqa: F401
    import src.models  # noqa: F401
    import src.perception  # noqa: F401

    print("[bootstrap_v2] All V2 dependencies & imports verified!", flush=True)


if __name__ == "__main__":
    main()
