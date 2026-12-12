"""Export GenD-CLIP ViT-B/16 ONNX locally from delta checkpoint + D:\\hf_cache."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from src.config import CACHE_ROOT, get_gend_vitb16_delta_path, get_gend_vitb16_onnx_path
from src.models.gend_clip import GenDCLIP


def export_local(
    delta_ckpt: Path,
    onnx_out: Path,
    backbone: str = "openai/clip-vit-base-patch16",
) -> Path:
    model = GenDCLIP(backbone_name=backbone, mode="gend")
    model.load_delta_checkpoint(delta_ckpt, map_location="cpu")
    model.eval()
    model.export_onnx(onnx_out, opset=17)

    # Parity check against PyTorch
    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    dummy = np.random.default_rng(0).standard_normal((2, 3, 224, 224)).astype(np.float32)
    with torch.no_grad():
        pt_out = model(torch.from_numpy(dummy))
    ort_z, ort_bin, ort_type = sess.run(None, {"pixel_values": dummy})
    max_diff = max(
        float(np.abs(pt_out["z_cls"].numpy() - ort_z).max()),
        float(np.abs(pt_out["logits_bin"].numpy() - ort_bin).max()),
        float(np.abs(pt_out["logits_type"].numpy() - ort_type).max()),
    )
    print(f"Exported {onnx_out} (max PyTorch vs ORT diff = {max_diff:.2e})")
    return onnx_out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--delta", type=Path, default=get_gend_vitb16_delta_path())
    p.add_argument("--out", type=Path, default=CACHE_ROOT / "weights" / "gend_vit_b16.onnx")
    p.add_argument("--backbone", type=str, default="openai/clip-vit-base-patch16")
    args = p.parse_args()
    export_local(args.delta, args.out, args.backbone)


if __name__ == "__main__":
    main()
