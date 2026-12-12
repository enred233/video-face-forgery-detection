"""Run inside Colab VM to verify A100 GPU, unpack code, and install missing lightweight packages."""

import os
import subprocess
import sys
from pathlib import Path


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    run(["nvidia-smi"])
    run(["df", "-h", "/content"])
    print("Python:", sys.version, flush=True)

    root = Path("/content/faceguard")
    root.mkdir(parents=True, exist_ok=True)
    run(["tar", "-xzf", "/content/faceguard_cloud_code.tar.gz", "-C", str(root)])

    os.environ["PIP_CACHE_DIR"] = "/content/cache/pip_cache"
    run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu", "gdown", "onnx", "efficientnet-pytorch==0.7.1"])

    import torch
    import onnxruntime as ort
    print("torch:", torch.__version__, "cuda_available:", torch.cuda.is_available(), "bf16:", torch.cuda.is_bf16_supported(), flush=True)
    print("ort providers:", ort.get_available_providers(), flush=True)

    sys.path.insert(0, str(root))
    import src.models  # noqa: F401
    import src.perception  # noqa: F401
    import train.cloud_pipeline  # noqa: F401
    print("Cloud smoke imports OK.", flush=True)


if __name__ == "__main__":
    main()
