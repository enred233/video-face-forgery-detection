"""Master detached cloud pipeline orchestrator running on Colab A100."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

ROOT = Path("/content/faceguard")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("FACEGUARD_CACHE_DIR", "/content/cache")
os.environ.setdefault("HF_HOME", "/content/cache/hf_cache")
os.environ.setdefault("TORCH_HOME", "/content/cache/torch_cache")
os.environ.setdefault("PIP_CACHE_DIR", "/content/cache/pip_cache")

from train.cloud_download import download_celebdf_v2, download_ffpp_and_dfd, download_weights
from train.cloud_export_cache import (
    build_presets_and_gallery,
    export_gend_onnx_and_verify,
    export_tracklet_npz_caches,
    pack_transfer_chunks,
)
from train.cloud_extract import build_extraction_tasks, run_parallel_extraction
from train.cloud_splicing import generate_spliced_datasets
from train.cloud_train_gend import run_experiment1_and_4_cloud

WORK = Path("/content/work")
STATUS_PATH = WORK / "status.json"


def update_status(stage: str, progress: float, message: str, **extra) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": stage,
        "progress": round(float(progress), 3),
        "message": message,
        "updated_at_epoch": round(time.time(), 1),
        **extra,
    }
    tmp = STATUS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATUS_PATH)
    print(f"[STATUS] [{progress*100:5.1f}%] {stage}: {message}", flush=True)


def main() -> None:
    t_start = time.time()
    weights_dir = Path("/content/weights")
    datasets_dir = Path("/content/datasets")
    hf_home = Path("/content/cache/hf_cache")
    spliced_dir = WORK / "spliced"
    raw_cache_dir = WORK / "raw_crops"
    exp_out_dir = WORK / "exp_outputs"
    track_cache_dir = WORK / "track_cache"
    presets_dir = WORK / "presets"
    gallery_dir = WORK / "gallery"
    transfer_dir = WORK / "transfer"
    yunet_path = ROOT / "models/yunet/face_detection_yunet_2023mar.onnx"

    try:
        update_status("download_weights", 0.02, "Downloading B4, ArcFace, CLIP ViT-B/16 & ViT-L/14 weights")
        download_weights(weights_dir, hf_home)

        update_status("download_ffpp_dfd", 0.08, "Downloading FF++ c23 & Google DFD c23 via kaldir server")
        dl_stats = download_ffpp_and_dfd(datasets_dir)

        update_status("download_celebdf", 0.22, "Downloading & unpacking Celeb-DF-v2")
        cdf_stats = download_celebdf_v2(datasets_dir)

        update_status("generate_spliced", 0.30, "Generating pixel-aligned local spliced videos")
        spliced_manifest = generate_spliced_datasets(datasets_dir / "FaceForensics++", spliced_dir)

        update_status("extract_faces", 0.36, "Running 12-core YuNet + dual alignment + GPU ArcFace + Tracker")
        tasks = build_extraction_tasks(datasets_dir, spliced_manifest, raw_cache_dir)
        manifest_path = WORK / "extract_manifest.json"
        manifest = run_parallel_extraction(
            tasks=tasks,
            yunet_path=yunet_path,
            arcface_onnx=weights_dir / "w600k_r50.onnx",
            manifest_out=manifest_path,
            workers=12,
        )

        update_status("train_gend", 0.56, "Training GenD-CLIP variants (Exp 1) & Exp 4 degradation sweep on A100 bf16")
        exp_res = run_experiment1_and_4_cloud(
            manifest=manifest,
            weights_dir=weights_dir,
            out_dir=exp_out_dir,
            device="cuda",
        )

        delta_vitb16 = exp_out_dir / "ckpts" / "gend_b16_sym_delta.pt"
        onnx_vitb16 = WORK / "gend_vit_b16.onnx"
        update_status("export_onnx", 0.80, "Exporting GenD-CLIP ViT-B/16 ONNX and checking parity")
        export_gend_onnx_and_verify(delta_vitb16, onnx_vitb16)

        update_status("export_track_cache", 0.84, "Exporting compact .npz tracklet caches for local TrackTempoNet")
        export_tracklet_npz_caches(manifest, delta_vitb16, track_cache_dir, device="cuda")

        update_status("build_presets_gallery", 0.92, "Building 4 preset defense assets & 20-celebrity Tab 2 gallery")
        build_presets_and_gallery(
            datasets_dir=datasets_dir,
            spliced_manifest=spliced_manifest,
            delta_ckpt=delta_vitb16,
            weights_dir=weights_dir,
            presets_out=presets_dir,
            gallery_out=gallery_dir,
            device="cuda",
        )

        # Free raw crop blobs to save disk before tarring transfer chunks
        if raw_cache_dir.exists():
            shutil.rmtree(raw_cache_dir)

        update_status("pack_transfer", 0.96, "Packing lightweight artifacts into <=20MB SHA-256 chunks")
        bundle_items = [
            (exp_out_dir / "ckpts", "models/gend_clip"),
            (onnx_vitb16, "weights/gend_vit_b16.onnx"),
            (exp_out_dir / "exp1_results.json", "outputs/exp1_static_backbone/exp1_results.json"),
            (exp_out_dir / "exp4_degradation_sweep.json", "outputs/exp4_calibration_robustness/exp4_degradation_sweep.json"),
            (spliced_dir / "spliced_manifest.json", "outputs/exp2_temporal_loc/spliced_manifest.json"),
            (track_cache_dir, "dl_track_cache/npz"),
            (presets_dir, "outputs/presets"),
            (gallery_dir, "gallery"),
        ]
        t_manifest = pack_transfer_chunks(bundle_items, transfer_dir, chunk_mb=20)

        elapsed = round(time.time() - t_start, 1)
        update_status(
            "done",
            1.0,
            f"All cloud tasks finished in {elapsed}s",
            elapsed_sec=elapsed,
            transfer_manifest=t_manifest,
            dl_stats=dl_stats,
            cdf_stats=cdf_stats,
        )
    except Exception as exc:
        tb = traceback.format_exc()
        print(tb, flush=True)
        update_status("failed", -1.0, str(exc), traceback=tb)
        sys.exit(1)


if __name__ == "__main__":
    main()
