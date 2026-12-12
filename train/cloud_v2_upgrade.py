"""Colab GPU V2 Upgrade Pipeline:
1. `--step exp6_defaker`:
   - Real GPU inference of `DefakerOne2 preview` (Qwen3.5-2B, 2 FPS uniform + 8s/2s sliding windows)
     on full-frame `.mp4` videos:
       * 160 balanced FF++ Test `.mp4` (40 original + 40 Deepfakes + 40 FaceSwap + 40 FaceShifter)
       * 115 FF++ Localized Pixel-Spliced Test `.mp4` (from Drive `spliced_videos.tar`)
       * 40 Full-AIGC Human Drama `.mp4` (`FilmBench`: 20 Kling V3 + 20 Seedance 2.0 from pinned HF revision)
       * 4 Preset Case `.mp4` (`case_1`..`case_4`)
   - Also extracts `FaceGuard` (`YuNet + ArcFace + GenD-CLIP B/16 & L/14`) tracklets on the 40 `FilmBench`
     full-AIGC `.mp4` clips so both branches are evaluated head-to-head on identical `.mp4` files!
2. `--step extract_l14_vol --volume <vol>`:
   - Volume-by-volume streaming unpack of `/content/drive/MyDrive/FaceGuard_DL_Backup_20261212/<vol>.tar`
     to `/content/keep_crops`, GPU `bf16` feature extraction with `GenD-CLIP ViT-L/14` (`z_dim=1024`)
     into `/content/work/track_cache_l14`, followed by immediate `rm -rf /content/keep_crops`.
3. `--step finalize_l14_and_train`:
   - Builds `track_index.json` for `ViT-L/14` (`9,356` clips), trains `TrackTempoNet-L/14` (`z_dim=1024`, BiGRU),
     runs Stage 4 calibration (`calibration_params_l14.json`), evaluates full Exp 2/3/4/5 + Exp 6 `L/14` scores,
     backs up `track_cache_l14_npz.tar` to Google Drive, and packs `<10 MB` `v2_cloud_results.tar.gz` for local transfer.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import cv2
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
import torch
from torch.utils.data import DataLoader

from data_tools.splits import (
    DFD_TEST_ACTORS,
    get_ffpp_clip_split_map,
    parse_celebdf_relpath,
    parse_dfd_filename,
)
from eval.calibrate_stage4 import calibrate_from_validation
from eval.metrics_utils import (
    bootstrap_ci,
    bootstrap_macro_f1,
    compute_aurc,
    compute_flips_per_min,
    compute_temporal_ap,
    compute_tpr_at_fpr,
)
from src.calibration.calibrator import CalibrationParams, sigmoid_np
from src.calibration.decision import decode_hysteresis_intervals
from src.cascade.aigc_router import DefakerOne2Router, DefakerRouterSettings, sha256_file
from src.config import CLIP_MEAN, CLIP_STD, YUNET_ONNX_PATH
from src.models.gend_clip import GenDCLIP
from src.models.track_tempo import TempoLoss, TrackTempoNet
from src.perception.align import align_face_dual
from src.perception.arcface import ArcFaceEmbedder, compute_identity_signals
from src.perception.detector import YuNetDetector
from src.perception.quality import compute_quality_6d
from src.perception.tracker import FaceTracker, bbox_iou
from train.cloud_download import (
    BUFFALO_L_URL,
    FFPP_BASE_URL,
    _download_batch,
    download_celebdf_v2,
    download_ffpp_and_dfd,
)
from train.cloud_splicing import _cosine_weights, _read_all_frames, _write_h264
from train.train_track_tempo import (
    TrackTempoDataset,
    _load_track_from_npz,
    build_local_track_index,
    evaluate_validation,
)

DRIVE_BACKUP_DIR = Path("/content/drive/MyDrive/FaceGuard_DL_Backup_20261212")
WORK_DIR = Path("/content/work")
V2_OUT_DIR = WORK_DIR / "v2_out"
KEEP_CROPS_DIR = Path("/content/keep_crops")
TRACK_CACHE_L14_DIR = WORK_DIR / "track_cache_l14"
WEIGHTS_DIR = Path("/content/weights")
REPO_ROOT = Path("/content/faceguard")


def _disk_free_gb(path: Path = Path("/content")) -> float:
    return shutil.disk_usage(path).free / (1024**3)


@torch.inference_mode()
def _infer_gend_crops(
    model: GenDCLIP,
    crops_224: np.ndarray,
    device: str,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(crops_224) == 0:
        return (
            np.zeros((0, model.hidden_size), dtype=np.float16),
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
        )
    mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
    zs, l_bins, l_types = [], [], []
    for s in range(0, len(crops_224), batch_size):
        x = torch.from_numpy(crops_224[s : s + batch_size]).to(device, non_blocking=True).permute(0, 3, 1, 2).float()
        x = (x / 255.0 - mean) / std
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            out = model(x)
        zs.append(out["z_cls"].half().cpu().numpy())
        l_bins.append(out["logits_bin"].float().cpu().numpy())
        l_types.append(out["logits_type"].float().cpu().numpy())
    return np.concatenate(zs, axis=0), np.concatenate(l_bins, axis=0), np.concatenate(l_types, axis=0)


def _ensure_v2_weights(weights_dir: Path, hf_home: Path) -> None:
    """Download ArcFace w600k_r50.onnx + CLIP ViT-B/16 & ViT-L/14 without legacy B4 dependencies."""
    import requests
    import zipfile
    from transformers import CLIPVisionModel

    weights_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_home)
    arc_path = weights_dir / "w600k_r50.onnx"
    if not arc_path.is_file():
        zip_path = weights_dir / "buffalo_l.zip"
        with requests.get(BUFFALO_L_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            with zip_path.open("wb") as f:
                for ch in r.iter_content(1024 * 1024):
                    if ch:
                        f.write(ch)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extract("w600k_r50.onnx", weights_dir)
        zip_path.unlink(missing_ok=True)
    print(f"[weights] w600k_r50.onnx ready ({arc_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16", use_safetensors=False)
    CLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14")


def _select_160_ffpp_test_tasks(dest_root: Path) -> list[dict[str, Any]]:
    """Deterministically select 40 original + 40 Deepfakes + 40 FaceSwap + 40 FaceShifter from FF++ Test."""
    import requests

    file_pairs = requests.get(FFPP_BASE_URL + "misc/filelist.json", timeout=30).json()
    orig_ids = sorted({str(x).zfill(3) for pair in file_pairs for x in pair})
    pair_stems = []
    for a, b in file_pairs:
        sa, sb = str(a).zfill(3), str(b).zfill(3)
        pair_stems.extend([f"{sa}_{sb}", f"{sb}_{sa}"])

    clip_split = get_ffpp_clip_split_map()
    test_origs = sorted([oid for oid in orig_ids if clip_split.get(oid) == "test"])[:40]
    test_pairs = sorted([s for s in pair_stems if clip_split.get(s) == "test"])[:40]

    items: list[dict[str, Any]] = []
    dl_tasks: list[tuple[str, Path]] = []

    for oid in test_origs:
        rel = f"original_sequences/youtube/c23/videos/{oid}.mp4"
        dst = dest_root / rel
        dl_tasks.append((FFPP_BASE_URL + rel, dst))
        items.append({
            "sample_id": f"ffpp_original_{oid}",
            "video_id": f"ffpp_original_{oid}",
            "dataset": "ffpp_test",
            "category": "real_camera",
            "method": "original",
            "clip": oid,
            "label": 0,
            "path": str(dst),
            "run_windows": False,
        })

    for method in ("Deepfakes", "FaceSwap", "FaceShifter"):
        for stem in test_pairs:
            rel = f"manipulated_sequences/{method}/c23/videos/{stem}.mp4"
            dst = dest_root / rel
            dl_tasks.append((FFPP_BASE_URL + rel, dst))
            items.append({
                "sample_id": f"ffpp_{method}_{stem}",
                "video_id": f"ffpp_{method}_{stem}",
                "dataset": "ffpp_test",
                "category": "real_shoot_faceswap",
                "method": method,
                "clip": stem,
                "label": 1,
                "path": str(dst),
                "run_windows": False,
            })

    # Also ensure Case 1 (Deepfakes 585_599) and Case 3 (FaceShifter 599_585) exist
    for c_key, method, stem in (("case_1", "Deepfakes", "585_599"), ("case_3", "FaceShifter", "599_585")):
        rel = f"manipulated_sequences/{method}/c23/videos/{stem}.mp4"
        dst = dest_root / rel
        dl_tasks.append((FFPP_BASE_URL + rel, dst))

    res = _download_batch(dl_tasks, max_workers=16, label="Exp6_FFPP_160")
    print(f"[exp6] FF++ 160 + presets download summary: {res}", flush=True)
    return items


def _download_filmbench_40(catalog_path: Path, dest_dir: Path) -> list[dict[str, Any]]:
    """Download 40 pinned FilmBench Chinese live-action human drama AIGC videos (20 Kling V3 + 20 Seedance 2.0)."""
    from huggingface_hub import hf_hub_download

    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    fb_rows = cat["selected_filmbench"][:40]
    repo_id = cat["repo"]
    revision = cat["revision"]
    dest_dir.mkdir(parents=True, exist_ok=True)

    items: list[dict[str, Any]] = []
    for i, row in enumerate(fb_rows):
        member = row["archive_member"]
        local_p = Path(
            hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=revision,
                filename=member,
                local_dir=str(dest_dir),
            )
        )
        got_sha = sha256_file(local_p)
        if got_sha != row["sha256"]:
            raise RuntimeError(f"FilmBench SHA-256 mismatch for {member}: {got_sha} != {row['sha256']}")
        items.append({
            "sample_id": row["sample_id"],
            "video_id": row["sample_id"],
            "dataset": "filmbench_aigc40",
            "category": "full_aigc",
            "method": row["generator"],
            "clip": Path(member).stem,
            "movie_type": row.get("movie_type", ""),
            "reference_movie": row.get("reference_movie", ""),
            "label": 1,
            "path": str(local_p),
            "video_sha256": got_sha,
            "run_windows": True,  # Run BOTH whole-video AND 8s/2s sliding-window recheck!
        })
        if (i + 1) % 10 == 0 or (i + 1) == len(fb_rows):
            print(f"[exp6] Downloaded & SHA-verified {i+1}/{len(fb_rows)} FilmBench AIGC clips", flush=True)
    return items


@torch.inference_mode()
def _evaluate_faceguard_on_raw_videos(
    items: list[dict[str, Any]],
    yunet: YuNetDetector,
    arc: ArcFaceEmbedder,
    gend_b16: GenDCLIP,
    gend_l14: GenDCLIP,
    device: str = "cuda",
) -> dict[str, dict[str, Any]]:
    """Extract raw face tracklets on-the-fly for FilmBench AIGC videos under both GenD B/16 & L/14."""
    out_features: dict[str, dict[str, Any]] = {}
    for idx, it in enumerate(items):
        vp = Path(it["path"])
        cap = cv2.VideoCapture(str(vp))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        step = max(int(round(fps / 6.0)), 1)

        tracker = FaceTracker(fps=fps, max_age_sec=1.5)
        fidx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if fidx % step == 0:
                faces = yunet.detect(frame)
                if faces:
                    c112, enriched = [], []
                    for f in faces:
                        al = align_face_dual(frame, f["landmarks_5x2"], return_112=True, return_224=True)
                        q6 = compute_quality_6d(
                            f["bbox_xywh"], (fw, fh), f["det_score"], al["crop_112_rgb"], f["landmarks_5x2"], al["lstsq_residual"]
                        )
                        c112.append(al["crop_112_rgb"])
                        enriched.append({**f, "quality_6d": q6, "crop_224_rgb": al["crop_224_rgb"]})
                    embs = arc.embed_crops(c112, batch_size=32)
                    tracker.step(fidx, fidx / max(fps, 1.0), enriched, embs)
            fidx += 1
        cap.release()

        tracks = tracker.finalize(min_length=2)
        b16_tracks, l14_tracks = [], []
        for trk in tracks[:3]:
            c224 = np.stack(trk.crops_224, axis=0)
            zb, lbb, ltb = _infer_gend_crops(gend_b16, c224, device=device)
            zl, lbl, ltl = _infer_gend_crops(gend_l14, c224, device=device)
            e_seq = np.stack(trk.embeddings, axis=0).astype(np.float32)
            id_sig = compute_identity_signals(e_seq, None)
            common = {
                "q_t": np.stack(trk.q_t_list).astype(np.float32),
                "min_sides": np.asarray(trk.min_sides, dtype=np.float32),
                "id_jitter": id_sig[:, 3].astype(np.float32),
                "timestamps": np.asarray(trk.timestamps, dtype=np.float32),
            }
            b16_tracks.append({**common, "z_cls": zb.astype(np.float32), "logits_bin": lbb, "logits_type": ltb})
            l14_tracks.append({**common, "z_cls": zl.astype(np.float32), "logits_bin": lbl, "logits_type": ltl})

        out_features[it["sample_id"]] = {
            "fps": fps,
            "total_frames": total if total > 0 else fidx,
            "num_tracks": len(tracks),
            "b16_tracks": b16_tracks,
            "l14_tracks": l14_tracks,
        }
        if (idx + 1) % 10 == 0 or (idx + 1) == len(items):
            print(f"[exp6] Extracted FaceGuard B/16 & L/14 tracks for {idx+1}/{len(items)} FilmBench videos", flush=True)
    return out_features


def step_exp6_defaker(require_drive: bool = True) -> None:
    """Stage 1: Run DefakerOne2 real GPU inference on 319 full-frame .mp4 videos + extract FilmBench FaceGuard tracks."""
    from huggingface_hub import snapshot_download

    V2_OUT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[exp6] Starting Stage 1 (free disk: {_disk_free_gb():.2f} GB, require_drive={require_drive})", flush=True)

    if require_drive:
        if not DRIVE_BACKUP_DIR.is_dir():
            raise FileNotFoundError(f"Google Drive backup directory not mounted: {DRIVE_BACKUP_DIR}")
        if not (WORK_DIR / "extract_manifest.json").is_file():
            subprocess.run(
                ["tar", "-xf", str(DRIVE_BACKUP_DIR / "outputs_and_models.tar"), "-C", str(WORK_DIR), "extract_manifest.json", "presets"],
                check=True,
            )
        if not (WORK_DIR / "spliced" / "spliced_manifest.json").is_file():
            subprocess.run(["tar", "-xf", str(DRIVE_BACKUP_DIR / "spliced_videos.tar"), "-C", str(WORK_DIR)], check=True)

    spliced_manifest = json.loads((WORK_DIR / "spliced" / "spliced_manifest.json").read_text(encoding="utf-8"))

    # 2. Prepare 160 FF++ Test .mp4 + 115 Spliced Test .mp4 + 40 FilmBench AIGC .mp4 + 4 Presets = 319 videos
    shared_ffpp = Path("/content/datasets/FaceForensics++")
    ffpp_mp4_dir = shared_ffpp if ((not require_drive) and shared_ffpp.is_dir()) else (WORK_DIR / "exp6_ffpp_mp4")
    ffpp_160 = _select_160_ffpp_test_tasks(ffpp_mp4_dir)

    spliced_115: list[dict[str, Any]] = []
    for idx, rec in enumerate(spliced_manifest["test"]):
        vp = Path(rec["video_path"])
        if not vp.is_file():
            vp = WORK_DIR / "spliced" / "test" / f"{rec['video_id']}.mp4"
        spliced_115.append({
            "sample_id": rec["video_id"],
            "video_id": rec["video_id"],
            "dataset": "ffpp_spliced_test",
            "category": "real_shoot_spliced",
            "method": rec["method"],
            "clip": rec["clip_stem"],
            "t_start": rec["t_start"],
            "t_end": rec["t_end"],
            "label": 1,
            "path": str(vp),
            "run_windows": idx < 25,  # Run sliding 8s/2s windows on first 25 spliced test clips too
        })

    filmbench_40 = _download_filmbench_40(
        REPO_ROOT / "data_tools" / "colab" / "filmbench_aigc40_catalog.json",
        WORK_DIR / "exp6_filmbench_mp4",
    )

    presets_4 = [
        {
            "sample_id": "preset_case_1",
            "video_id": "preset_case_1",
            "dataset": "presets",
            "category": "preset",
            "method": "Deepfakes",
            "clip": "585_599",
            "label": 1,
            "path": str(ffpp_mp4_dir / "manipulated_sequences/Deepfakes/c23/videos/585_599.mp4"),
            "run_windows": True,
        },
        {
            "sample_id": "preset_case_2",
            "video_id": "preset_case_2",
            "dataset": "presets",
            "category": "preset",
            "method": "Spliced_Deepfakes",
            "clip": "case_2_source",
            "label": 1,
            "path": str(WORK_DIR / "presets/case_2/source.mp4"),
            "run_windows": True,
        },
        {
            "sample_id": "preset_case_3",
            "video_id": "preset_case_3",
            "dataset": "presets",
            "category": "preset",
            "method": "FaceShifter",
            "clip": "599_585",
            "label": 1,
            "path": str(ffpp_mp4_dir / "manipulated_sequences/FaceShifter/c23/videos/599_585.mp4"),
            "run_windows": True,
        },
        {
            "sample_id": "preset_case_4",
            "video_id": "preset_case_4",
            "dataset": "presets",
            "category": "preset",
            "method": "CelebDF",
            "clip": "case_4_source",
            "label": 1,
            "path": str(WORK_DIR / "presets/case_4/source.mp4"),
            "run_windows": True,
        },
    ]

    all_videos = ffpp_160 + spliced_115 + filmbench_40 + presets_4
    print(f"[exp6] Prepared {len(all_videos)} full-frame .mp4 videos for DefakerOne2 inference", flush=True)

    # 3. Extract FaceGuard B/16 & L/14 tracklet features on the 40 FilmBench AIGC clips before deleting videos
    _ensure_v2_weights(WEIGHTS_DIR, Path("/content/cache/hf_cache"))
    yunet = YuNetDetector(model_path=YUNET_ONNX_PATH, score_threshold=0.80)
    arc = ArcFaceEmbedder(onnx_path=WEIGHTS_DIR / "w600k_r50.onnx")
    gend_b16 = GenDCLIP(backbone_name="openai/clip-vit-base-patch16", mode="gend").to("cuda")
    gend_b16.load_delta_checkpoint(REPO_ROOT / "models/gend_clip/gend_vit_b16_delta.pt", map_location="cuda")
    gend_b16.eval()
    gend_l14 = GenDCLIP(backbone_name="openai/clip-vit-large-patch14", mode="gend").to("cuda")
    gend_l14.load_delta_checkpoint(REPO_ROOT / "models/gend_clip/gend_l14_sym_delta.pt", map_location="cuda")
    gend_l14.eval()

    fb_tracks = _evaluate_faceguard_on_raw_videos(filmbench_40, yunet, arc, gend_b16, gend_l14, device="cuda")
    serializable_fb = {}
    for sid, rec in fb_tracks.items():
        serializable_fb[sid] = {
            "fps": rec["fps"],
            "total_frames": rec["total_frames"],
            "num_tracks": rec["num_tracks"],
            "b16_tracks": [
                {k: np.round(v, 5).tolist() for k, v in t.items()}
                for t in rec["b16_tracks"]
            ],
            "l14_tracks": [
                {k: np.round(v, 5).tolist() for k, v in t.items()}
                for t in rec["l14_tracks"]
            ],
        }
    (V2_OUT_DIR / "filmbench40_faceguard_tracks.json").write_text(
        json.dumps(serializable_fb, ensure_ascii=False), encoding="utf-8"
    )
    del gend_b16, gend_l14, arc, yunet
    torch.cuda.empty_cache()

    # 4. Download pinned DefakerOne2 preview checkpoint & run inference across all 319 .mp4 videos
    defaker_dir = WEIGHTS_DIR / "defakerone2"
    if not (defaker_dir / "preview" / "config.json").is_file():
        print("[exp6] Downloading pinned qcf568/DefakerOne2 preview checkpoint...", flush=True)
        snapshot_download(
            repo_id="qcf568/DefakerOne2",
            revision="00111bb17f534a42fa66ccd07bb82390a0019174",
            allow_patterns=["preview/*", "README.md", "LICENSE*"],
            local_dir=str(defaker_dir),
        )

    settings = DefakerRouterSettings(
        dtype="bfloat16" if torch.cuda.is_bf16_supported() else "float16",
        device="cuda:0",
        attn_implementation="sdpa",
        fps=2.0,
        min_frames=4,
        max_frames=32,
        max_video_pixels=8388608,
        threshold=0.50,
    )
    router = DefakerOne2Router(settings=settings, model_path=defaker_dir / "preview")

    scores_jsonl = V2_OUT_DIR / "defaker_video_scores.jsonl"
    done_ids: set[str] = set()
    if scores_jsonl.is_file():
        for ln in scores_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("score_fake") is not None:
                    done_ids.add(r["sample_id"])

    t0 = time.time()
    latencies: list[float] = []
    with scores_jsonl.open("a", encoding="utf-8") as out_f:
        for idx, item in enumerate(all_videos):
            if item["sample_id"] in done_ids:
                continue
            vp = Path(item["path"])
            v_sha = item.get("video_sha256") or sha256_file(vp)
            res = router.route_video(
                vp,
                sample_id=item["sample_id"],
                run_sliding_windows=bool(item.get("run_windows", False)),
                prefer_precomputed=False,
            )
            if res.mode != "online_model" or res.whole_video_score is None:
                raise RuntimeError(f"DefakerOne2 online forward failed on {vp}: {res.message}")
            latencies.append(res.latency_s)
            row = {
                "sample_id": item["sample_id"],
                "video_id": item["video_id"],
                "video_name": vp.name,
                "rel_key": f"{vp.parent.name}/{vp.name}",
                "dataset": item["dataset"],
                "category": item["category"],
                "method": item["method"],
                "clip": item["clip"],
                "true_label": item["label"],
                "video_sha256": v_sha,
                "score_fake": round(float(res.whole_video_score), 6),
                "max_window_score": round(float(res.max_window_score), 6) if res.max_window_score is not None else None,
                "pred_label": int(res.whole_video_score >= 0.50),
                "windows": res.windows,
                "latency_s": round(float(res.latency_s), 4),
            }
            if "t_start" in item:
                row["t_start"] = item["t_start"]
                row["t_end"] = item["t_end"]
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_f.flush()

            if (idx + 1) % 25 == 0 or (idx + 1) == len(all_videos):
                peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
                print(
                    f"[exp6:DefakerOne2] {idx+1}/{len(all_videos)} | last={item['sample_id']} "
                    f"score={res.whole_video_score:.4f} | peak_vram={peak_gib:.2f} GiB",
                    flush=True,
                )

    meta = {
        "total_videos_evaluated": len(all_videos),
        "wall_seconds": round(time.time() - t0, 2),
        "median_latency_s": round(float(np.median(latencies)), 4) if latencies else 0.0,
        "p95_latency_s": round(float(np.percentile(latencies, 95)), 4) if latencies else 0.0,
        "gpu_name": torch.cuda.get_device_name(0),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        "settings": {
            "hf_repo": settings.hf_repo,
            "revision": settings.revision,
            "subfolder": settings.subfolder,
            "dtype": settings.dtype,
            "fps": settings.fps,
            "min_frames": settings.min_frames,
            "max_frames": settings.max_frames,
            "max_video_pixels": settings.max_video_pixels,
            "window_sec": settings.window_sec,
            "stride_sec": settings.stride_sec,
            "threshold": settings.threshold,
        },
        "packages": {
            pkg: importlib.metadata.version(pkg)
            for pkg in ("torch", "torchvision", "transformers", "accelerate", "av", "numpy")
        },
    }
    (V2_OUT_DIR / "defaker_run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # Clean up heavy video & LLM weights before Stage 2 streaming extraction
    del router
    torch.cuda.empty_cache()
    cleanup_targets = [defaker_dir, WORK_DIR / "exp6_filmbench_mp4"]
    if require_drive:
        cleanup_targets.extend([ffpp_mp4_dir, WORK_DIR / "spliced"])
    for cleanup_p in cleanup_targets:
        if cleanup_p.exists():
            shutil.rmtree(cleanup_p)
    print(f"[exp6] Stage 1 complete! Free disk after cleanup: {_disk_free_gb():.2f} GB", flush=True)


def _resolve_raw_crop_path(raw_str: str) -> Path:
    """Map manifest `out_npz` (`/content/work/raw_crops/<rel>`) onto `/content/keep_crops/<rel>`."""
    s = raw_str.replace("\\", "/")
    for prefix in ("/content/work/raw_crops/", "/content/keep_crops/"):
        if s.startswith(prefix):
            return KEEP_CROPS_DIR / s[len(prefix) :]
    return Path(s)


def step_extract_l14_vol(volume_name: str) -> None:
    """Stage 2A: Unpack ONE raw_crops_*.tar volume, extract GenD-CLIP ViT-L/14 .npz tracklets, delete raw crops."""
    tar_path = DRIVE_BACKUP_DIR / f"{volume_name}.tar"
    if not tar_path.is_file():
        raise FileNotFoundError(f"Missing backup volume: {tar_path}")

    manifest_path = WORK_DIR / "extract_manifest.json"
    if not manifest_path.is_file():
        subprocess.run(
            ["tar", "-xf", str(DRIVE_BACKUP_DIR / "outputs_and_models.tar"), "-C", str(WORK_DIR), "extract_manifest.json"],
            check=True,
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if KEEP_CROPS_DIR.exists():
        shutil.rmtree(KEEP_CROPS_DIR)
    KEEP_CROPS_DIR.mkdir(parents=True, exist_ok=True)
    TRACK_CACHE_L14_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[l14:{volume_name}] Unpacking {tar_path.stat().st_size / (1024**3):.2f} GB -> {KEEP_CROPS_DIR} (free={_disk_free_gb():.1f} GB)...", flush=True)
    subprocess.run(["tar", "-xf", str(tar_path), "-C", str(KEEP_CROPS_DIR)], check=True)
    print(f"[l14:{volume_name}] Unpacked in {time.time() - t0:.1f}s (free={_disk_free_gb():.1f} GB). Loading GenD-CLIP ViT-L/14...", flush=True)

    os.environ["HF_HOME"] = "/content/cache/hf_cache"
    model = GenDCLIP(backbone_name="openai/clip-vit-large-patch14", mode="gend").to("cuda")
    model.load_delta_checkpoint(REPO_ROOT / "models/gend_clip/gend_l14_sym_delta.pt", map_location="cuda")
    model.eval()

    active_entries = [m for m in manifest if _resolve_raw_crop_path(m["out_npz"]).is_file()]
    print(f"[l14:{volume_name}] Found {len(active_entries)} manifest clips in this volume.", flush=True)
    if len(active_entries) == 0:
        raise RuntimeError(f"Zero manifest clips matched after unpacking {volume_name}.tar!")

    packed_new = 0
    for idx, m in enumerate(active_entries):
        raw_p = _resolve_raw_crop_path(m["out_npz"])
        rel_out = Path(m["dataset"]) / m["split"] / f"{raw_p.stem}.npz"
        dst_p = TRACK_CACHE_L14_DIR / rel_out
        if dst_p.is_file():
            continue
        sidecar_p = raw_p.with_suffix(".track.npz")
        if not sidecar_p.is_file():
            continue

        with np.load(raw_p, allow_pickle=False) as d:
            fi = d["frame_indices"]
            if len(fi) == 0:
                continue
            fps = float(d["fps"])
            total_frames = int(d["total_frames"])
            bboxes = d["bboxes"]
            q_t = d["q_t"]
            crops_224 = d["crops_224"]

        with np.load(sidecar_p, allow_pickle=False) as sd:
            e_t = sd["e_t"].astype(np.float32)
            track_ids = sd["track_ids"]
            is_fg = sd["is_foreground"]

        z_cls, logits_bin, logits_type = _infer_gend_crops(model, crops_224, device="cuda", batch_size=256)

        unique_tids = np.unique(track_ids)
        keep_tids: list[int] = []
        track_arrays: dict[str, np.ndarray] = {}
        keep_full_e = m["dataset"] in ("dfd", "celebdf", "preset_case2")

        for tid in unique_tids:
            sel = np.where(track_ids == tid)[0]
            if len(sel) < 3:
                continue
            order = np.argsort(fi[sel])
            sel = sel[order]
            t_fi = fi[sel]
            t_e = e_t[sel]
            norms = np.linalg.norm(t_e, axis=-1, keepdims=True)
            t_e = t_e / np.maximum(norms, 1e-8)
            jitter = np.zeros((len(sel),), dtype=np.float32)
            if len(sel) > 1:
                jitter[1:] = np.clip(1.0 - np.sum(t_e[1:] * t_e[:-1], axis=-1), 0.0, 2.0)
            e_mean = t_e.mean(axis=0)
            e_mean = e_mean / max(float(np.linalg.norm(e_mean)), 1e-8)

            prefix = f"t{int(tid)}_"
            track_arrays[prefix + "frame_indices"] = t_fi.astype(np.int32)
            track_arrays[prefix + "timestamps"] = (t_fi / max(fps, 1.0)).astype(np.float32)
            track_arrays[prefix + "bboxes"] = bboxes[sel].astype(np.float32)
            track_arrays[prefix + "min_sides"] = np.minimum(bboxes[sel, 2], bboxes[sel, 3]).astype(np.float32)
            track_arrays[prefix + "q_t"] = q_t[sel].astype(np.float32)
            track_arrays[prefix + "z_cls"] = z_cls[sel]  # (T, 1024) float16
            track_arrays[prefix + "logits_bin"] = logits_bin[sel].astype(np.float32)
            track_arrays[prefix + "logits_type"] = logits_type[sel].astype(np.float32)
            track_arrays[prefix + "id_jitter"] = jitter
            track_arrays[prefix + "e_mean"] = e_mean.astype(np.float32)
            track_arrays[prefix + "is_fg"] = is_fg[sel].astype(bool)
            if keep_full_e:
                track_arrays[prefix + "e_t"] = t_e.astype(np.float16)
            keep_tids.append(int(tid))

        if not keep_tids:
            continue

        dst_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            dst_p,
            fps=np.float32(fps),
            total_frames=np.int32(total_frames),
            track_ids=np.asarray(keep_tids, dtype=np.int32),
            **track_arrays,
        )
        packed_new += 1
        if (idx + 1) % 500 == 0 or (idx + 1) == len(active_entries):
            print(f"[l14:{volume_name}] {idx+1}/{len(active_entries)} processed ({packed_new} new .npz)", flush=True)

    shutil.rmtree(KEEP_CROPS_DIR, ignore_errors=True)
    del model
    torch.cuda.empty_cache()
    free_now = _disk_free_gb()
    print(f"[l14:{volume_name}] Done in {time.time() - t0:.1f}s! Removed raw crops. DISK_FREE_GB={free_now:.2f}", flush=True)


@torch.inference_mode()
def _evaluate_l14_benchmarks(
    npz_root: Path,
    model: TrackTempoNet,
    calib: CalibrationParams,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Evaluate TrackTempoNet-L/14 across Exp 2, Exp 3, Exp 4, Exp 5, and save per-video test scores for Exp 6."""
    model.eval()
    model_cpu = model.cpu()
    tau_high, tau_low = calib.get_thresholds("balanced_5pct")
    records = json.loads((npz_root / "track_index.json").read_text(encoding="utf-8"))

    # --- 1. Exp 2 Temporal Localization & Flicker / BG-FPR ---
    spliced_test, pure_real_test, bg_passerby_test = [], [], []
    for r in records:
        npz_p = npz_root / r["track_npz"]
        if not npz_p.is_file():
            continue
        with np.load(npz_p, allow_pickle=False) as d:
            tids = [int(x) for x in d["track_ids"]]
        if not tids:
            continue
        if r["dataset"] == "spliced" and r["split"] == "test":
            spliced_test.append({"video_id": r["video_id"], "npz_path": npz_p, "tid": tids[0], "spliced_meta": r["spliced_meta"]})
        elif r["dataset"] == "ffpp" and r["split"] == "test":
            if r["method"] == "original":
                pure_real_test.append({"npz_path": npz_p, "tid": tids[0]})
            elif r["method"] != "FaceShifter":
                for tid in tids:
                    trk = _load_track_from_npz(npz_p, tid)
                    if float(trk["is_fg"].mean()) < 0.3 and len(trk["z_cls"]) >= 8:
                        bg_passerby_test.append({"npz_path": npz_p, "tid": tid})

    def _prob_fn(trk: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        T = len(trk["z_cls"])
        id_f = np.zeros((1, T, 4), dtype=np.float32)
        id_f[0, :, 3] = trk["id_jitter"]
        out = model_cpu(
            torch.from_numpy(trk["z_cls"][None, ...]),
            torch.from_numpy(trk["logits_bin"][None, ...]),
            torch.from_numpy(trk["logits_type"][None, ...]),
            torch.from_numpy(trk["q_t"][None, ...]),
            torch.from_numpy(id_f),
        )
        probs = np.asarray(sigmoid_np(out["frame_logits"][0].numpy() / max(calib.temp_fake, 1e-4)), dtype=np.float32)
        gates = out["quality_gate"][0].numpy()
        return probs, gates

    gt_map = {it["video_id"]: (it["spliced_meta"]["t_start"], it["spliced_meta"]["t_end"]) for it in spliced_test}
    seg_preds, all_yf, all_pf = [], [], []
    per_video_scores: dict[str, dict[str, Any]] = {}

    for it in spliced_test:
        trk = _load_track_from_npz(it["npz_path"], it["tid"])
        ts, fi = trk["timestamps"], trk["frame_indices"]
        probs, _ = _prob_fn(trk)
        meta = it["spliced_meta"]
        yf = ((ts >= meta["t_start"]) & (ts <= meta["t_end"])).astype(np.int32)
        pf = (probs >= tau_high).astype(np.int32)
        all_yf.append(yf)
        all_pf.append(pf)
        ivs = decode_hysteresis_intervals(ts, fi, probs, tau_high=tau_high, tau_low=tau_low, min_duration_sec=0.5, merge_gap_sec=0.3)
        for iv in ivs:
            seg_preds.append({"video_id": it["video_id"], "t_start": iv.t_start, "t_end": iv.t_end, "score": iv.mean_prob})
        k = max(1, int(np.ceil(0.20 * len(probs))))
        trk_score = float(np.sort(probs)[-k:].mean())
        per_video_scores[it["video_id"]] = {
            "track_fake_prob": round(trk_score, 5),
            "pred_alert": int(trk_score >= tau_high or len(ivs) > 0),
            "intervals": [iv.to_dict() for iv in ivs],
        }

    flips_list, real_fp, real_tot = [], 0, 0
    for it in pure_real_test:
        trk = _load_track_from_npz(it["npz_path"], it["tid"])
        probs, _ = _prob_fn(trk)
        b = (probs >= tau_high).astype(np.int32)
        dur = float(trk["timestamps"][-1] - trk["timestamps"][0]) if len(trk["timestamps"]) > 1 else 1.0
        flips_list.append(compute_flips_per_min(b, max(dur, 0.5)))
        real_fp += int(b.sum())
        real_tot += int(len(b))

    bg_fp, bg_tot = 0, 0
    for it in bg_passerby_test:
        trk = _load_track_from_npz(it["npz_path"], it["tid"])
        probs, _ = _prob_fn(trk)
        b = (probs >= tau_high) & (trk["min_sides"] >= 48.0)
        bg_fp += int(b.sum())
        bg_tot += int(len(probs))

    exp2_l14 = {
        "method": "TrackTempoNet-L/14-BiGRU (Cloud High-Precision)",
        "ap_tiou_0_30": round(compute_temporal_ap(seg_preds, gt_map, 0.30) * 100.0, 2),
        "ap_tiou_0_50": round(compute_temporal_ap(seg_preds, gt_map, 0.50) * 100.0, 2),
        "ap_tiou_0_75": round(compute_temporal_ap(seg_preds, gt_map, 0.75) * 100.0, 2),
        "frame_f1": round(float(f1_score(np.concatenate(all_yf), np.concatenate(all_pf), zero_division=0)) * 100.0, 2),
        "real_flips_per_min": round(float(np.mean(flips_list)), 2),
        "real_frame_fpr": round(100.0 * real_fp / max(real_tot, 1), 2),
        "bg_fpr": round(100.0 * bg_fp / max(bg_tot, 1), 2),
    }

    # --- 2. Exp 3 4-Quadrant on DFD Test-10 & Celeb-DF-v2 Cross-Interview ---
    dfd_items, dfd_refs = [], defaultdict(list)
    celeb_test, celeb_refs = [], defaultdict(list)
    for r in records:
        npz_p = npz_root / r["track_npz"]
        if not npz_p.is_file():
            continue
        with np.load(npz_p, allow_pickle=False) as d:
            tids = [int(x) for x in d["track_ids"]]
        if not tids:
            continue
        if r["dataset"] == "dfd" and r["split"] == "test":
            info = parse_dfd_filename(r["clip"])
            if info["target_portrait_actor"] not in DFD_TEST_ACTORS:
                continue
            it = {"npz_path": npz_p, "tid": tids[0], "clip": r["clip"], "is_fake": bool(info["is_fake"]), "target_actor": info["target_portrait_actor"], "scene": info["scene"]}
            dfd_items.append(it)
            if not info["is_fake"]:
                dfd_refs[info["target_portrait_actor"]].append(it)
        elif r["dataset"] == "celebdf":
            info = parse_celebdf_relpath(r["clip"])
            it = {"npz_path": npz_p, "tid": tids[0], "clip": r["clip"], "is_fake": bool(r["celeb_label"] == 1), "target_actor": info["target_portrait_actor"], "interview_id": info["interview_id"]}
            if r["split"] == "test518":
                celeb_test.append(it)
            if not it["is_fake"] and info["folder"] == "Celeb-real":
                celeb_refs[info["target_portrait_actor"]].append(it)

    def _eval_4q(items: list[dict], refs: dict[str, list[dict]], scene_key: str) -> dict[str, Any]:
        actors = sorted(refs.keys())
        gt_q, pred_q, yt_a, ys_a, nr_t, nr_s = [], [], [], [], [], []
        for idx, it in enumerate(items):
            ta, q_sc = it["target_actor"], it[scene_key]
            pair_specs = []
            same_cands = [rf for rf in refs.get(ta, []) if rf[scene_key] != q_sc]
            if same_cands:
                pair_specs.append((same_cands[0], 1 if it["is_fake"] else 0))
            other_actors = [a for a in actors if a != ta]
            if other_actors:
                oa = other_actors[idx % len(other_actors)]
                pair_specs.append((refs[oa][0], 3 if it["is_fake"] else 2))
            for rf, gq in pair_specs:
                q_trk = _load_track_from_npz(it["npz_path"], it["tid"])
                r_trk = _load_track_from_npz(rf["npz_path"], rf["tid"])
                e_seq = q_trk.get("e_t", np.repeat(q_trk["e_mean"][None, :], len(q_trk["z_cls"]), axis=0))
                id_feats = compute_identity_signals(e_seq, r_trk["e_mean"][None, :])
                out = model_cpu(
                    torch.from_numpy(q_trk["z_cls"][None, ...]),
                    torch.from_numpy(q_trk["logits_bin"][None, ...]),
                    torch.from_numpy(q_trk["logits_type"][None, ...]),
                    torch.from_numpy(q_trk["q_t"][None, ...]),
                    torch.from_numpy(id_feats[None, ...]),
                )
                cal_p = np.asarray(sigmoid_np(out["frame_logits"][0].numpy() / max(calib.temp_fake, 1e-4)), dtype=np.float32)
                k = max(1, int(np.ceil(0.20 * len(cal_p))))
                fp = float(np.sort(cal_p)[-k:].mean())
                ip = float(sigmoid_np(float(out["id_match_logit"][0].item()) / max(calib.temp_id, 1e-4)))

                out_nr = model_cpu(
                    torch.from_numpy(q_trk["z_cls"][None, ...]),
                    torch.from_numpy(q_trk["logits_bin"][None, ...]),
                    torch.from_numpy(q_trk["logits_type"][None, ...]),
                    torch.from_numpy(q_trk["q_t"][None, ...]),
                    torch.from_numpy(id_feats[None, ...]),
                    force_ref_drop=True,
                )
                nr_p = np.asarray(sigmoid_np(out_nr["frame_logits"][0].numpy() / max(calib.temp_fake, 1e-4)), dtype=np.float32)
                nr_t.append(int(it["is_fake"]))
                nr_s.append(float(np.sort(nr_p)[-k:].mean()))

                t_flag, f_flag = (ip >= calib.tau_id_match), (fp >= tau_high)
                pq = (1 if f_flag else 0) if t_flag else (3 if f_flag else 2)
                gt_q.append(gq)
                pred_q.append(pq)
                yt_a.append(int(gq == 1))
                ys_a.append(ip * fp)

        yt_q_arr = np.asarray(gt_q, dtype=np.int32)
        yp_q_arr = np.asarray(pred_q, dtype=np.int32)
        yt_a_arr = np.asarray(yt_a, dtype=np.int32)
        ys_a_arr = np.asarray(ys_a, dtype=np.float64)
        return {
            "n_pairs": len(gt_q),
            "macro_f1": bootstrap_macro_f1(yt_q_arr, yp_q_arr, n_boot=1000, seed=42),
            "q2_alert_auroc": bootstrap_ci(yt_a_arr, ys_a_arr, roc_auc_score, n_boot=1000, seed=42),
            "tpr_at_fpr_5pct": bootstrap_ci(yt_a_arr, ys_a_arr, lambda t, s: compute_tpr_at_fpr(t, s, 0.05), n_boot=1000, seed=42),
            "tpr_at_fpr_1pct": bootstrap_ci(yt_a_arr, ys_a_arr, lambda t, s: compute_tpr_at_fpr(t, s, 0.01), n_boot=1000, seed=42),
            "general_mode_has_ref_0_auroc": round(float(roc_auc_score(nr_t, nr_s)), 5),
            "confusion_matrix": confusion_matrix(yt_q_arr, yp_q_arr, labels=[0, 1, 2, 3]).tolist(),
        }

    exp3_l14 = {
        "dfd_test10": _eval_4q(dfd_items, dfd_refs, "scene"),
        "celebdf_cross_interview": _eval_4q(celeb_test, celeb_refs, "interview_id"),
    }

    # --- 3. Exp 5 Per-Category Error Breakdown + Per-Video Test Scores + Split Risk-Coverage ---
    by_cat: dict[str, dict[str, Any]] = {}
    rc_indomain_r, rc_indomain_c = [], []
    rc_fs_r, rc_fs_c = [], []

    for r in records:
        ds, sp = r["dataset"], r["split"]
        if not ((ds == "ffpp" and sp == "test") or (ds == "celebdf" and sp == "test518")):
            continue
        npz_p = npz_root / r["track_npz"]
        if not npz_p.is_file():
            continue
        with np.load(npz_p, allow_pickle=False) as d:
            tids = [int(x) for x in d["track_ids"]]
        if not tids:
            continue

        # Primary tracklet for video-level error breakdown & Exp 6 pairing
        trk0 = _load_track_from_npz(npz_p, tids[0])
        is_fg0 = float(trk0["is_fg"].mean()) >= 0.5
        if ds == "ffpp":
            y_true = 1 if (r["method"] != "original" and is_fg0) else 0
            method = r["method"]
        else:
            y_true = int(r["celeb_label"])
            method = "CelebDF_fake" if y_true == 1 else "CelebDF_real"

        probs0, _ = _prob_fn(trk0)
        k = max(1, int(np.ceil(0.20 * len(probs0))))
        score0 = float(np.sort(probs0)[-k:].mean())
        pred0 = int(score0 >= tau_high)
        per_video_scores[r["video_id"]] = {
            "track_fake_prob": round(score0, 5),
            "pred_alert": pred0,
            "y_true": y_true,
            "method": method,
        }

        c = by_cat.setdefault(method, {"n": 0, "errors": 0, "fp": 0, "fn": 0, "scores": [], "labels": []})
        c["n"] += 1
        c["scores"].append(score0)
        c["labels"].append(y_true)
        if pred0 != y_true:
            c["errors"] += 1
            if y_true == 0:
                c["fp"] += 1
            else:
                c["fn"] += 1

        # Also collect frame-level Risk-Coverage on FF++ Test (in-domain + BG vs unseen FaceShifter)
        if ds == "ffpp":
            for tid in tids:
                trk = _load_track_from_npz(npz_p, tid)
                is_fg = float(trk["is_fg"].mean()) >= 0.5
                yf = 1 if (r["method"] != "original" and is_fg) else 0
                probs, gates = _prob_fn(trk)
                for p, g, m in zip(probs, gates, trk["min_sides"]):
                    err = 1.0 if (1 if p >= tau_high else 0) != yf else 0.0
                    conf = float(g) * float(np.clip((m - 32.0) / 32.0, 0.05, 1.0)) * (0.5 + abs(float(p) - tau_high))
                    if r["method"] != "FaceShifter":
                        rc_indomain_r.append(err)
                        rc_indomain_c.append(conf)
                    if r["method"] in ("FaceShifter", "original"):
                        rc_fs_r.append(err)
                        rc_fs_c.append(conf)

    # Compute FaceShifter & Celeb-DF track-level AUROC under TrackTempoNet-L/14
    fs_y = by_cat["original"]["labels"] + by_cat["FaceShifter"]["labels"]
    fs_s = by_cat["original"]["scores"] + by_cat["FaceShifter"]["scores"]
    celeb_y = by_cat["CelebDF_real"]["labels"] + by_cat["CelebDF_fake"]["labels"]
    celeb_s = by_cat["CelebDF_real"]["scores"] + by_cat["CelebDF_fake"]["scores"]

    cat_summary = {}
    for k_cat, c in by_cat.items():
        cat_summary[k_cat] = {
            "n": c["n"],
            "errors": c["errors"],
            "fp": c["fp"],
            "fn": c["fn"],
            "error_rate_pct": round(100.0 * c["errors"] / max(c["n"], 1), 2),
            "mean_score": round(float(np.mean(c["scores"])), 4),
        }

    aurc_in, _, _ = compute_aurc(np.asarray(rc_indomain_r), np.asarray(rc_indomain_c))
    aurc_fs, _, _ = compute_aurc(np.asarray(rc_fs_r), np.asarray(rc_fs_c))

    # Also score FilmBench 40 AIGC tracks with TrackTempoNet-L/14 if available
    fb_tracks_json = V2_OUT_DIR / "filmbench40_faceguard_tracks.json"
    if fb_tracks_json.is_file():
        fb_data = json.loads(fb_tracks_json.read_text(encoding="utf-8"))
        for sid, rec in fb_data.items():
            best_s = 0.0
            for trk in rec.get("l14_tracks", []):
                z = np.asarray(trk["z_cls"], dtype=np.float32)
                if len(z) == 0:
                    continue
                probs, _ = _prob_fn({
                    "z_cls": z,
                    "logits_bin": np.asarray(trk["logits_bin"], dtype=np.float32),
                    "logits_type": np.asarray(trk["logits_type"], dtype=np.float32),
                    "q_t": np.asarray(trk["q_t"], dtype=np.float32),
                    "id_jitter": np.asarray(trk["id_jitter"], dtype=np.float32),
                })
                kk = max(1, int(np.ceil(0.20 * len(probs))))
                best_s = max(best_s, float(np.sort(probs)[-kk:].mean()))
            per_video_scores[sid] = {
                "track_fake_prob": round(best_s, 5),
                "pred_alert": int(best_s >= tau_high),
                "num_tracks": rec["num_tracks"],
                "y_true": 1,
                "method": "FilmBench_AIGC",
            }

    full_eval = {
        "track_tempo_l14_auroc": {
            "faceshifter_track_auroc": round(float(roc_auc_score(fs_y, fs_s)), 5),
            "celebdf_518_track_auroc": round(float(roc_auc_score(celeb_y, celeb_s)), 5),
        },
        "exp2_temporal_l14": exp2_l14,
        "exp3_quadrant_l14": exp3_l14,
        "exp4_aurc_l14": {
            "indomain_aurc": round(aurc_in, 5),
            "faceshifter_aurc": round(aurc_fs, 5),
            "faceshifter_full_risk": round(float(np.mean(rc_fs_r)), 5),
        },
        "exp5_by_category_l14": cat_summary,
    }
    return full_eval, per_video_scores


def step_finalize_l14_and_train(backup_to_drive: bool = True) -> None:
    """Stage 2B: Write L/14 track_index.json, train TrackTempoNet-L/14, calibrate, evaluate, backup & bundle."""
    V2_OUT_DIR.mkdir(parents=True, exist_ok=True)
    skel_idx = WORK_DIR / "track_skeleton" / "track_index.json"
    if (WORK_DIR / "extract_manifest.json").is_file():
        manifest = json.loads((WORK_DIR / "extract_manifest.json").read_text(encoding="utf-8"))
    elif skel_idx.is_file():
        manifest = json.loads(skel_idx.read_text(encoding="utf-8"))
    else:
        raise FileNotFoundError("Neither extract_manifest.json nor track_skeleton/track_index.json found")

    index_records: list[dict[str, Any]] = []
    for m in manifest:
        if "track_npz" in m:
            rel_out = Path(m["track_npz"].replace("\\", "/"))
        else:
            raw_p = Path(m["out_npz"])
            rel_out = Path(m["dataset"]) / m["split"] / f"{raw_p.stem}.npz"
        dst_p = TRACK_CACHE_L14_DIR / rel_out
        if dst_p.is_file():
            index_records.append({**m, "track_npz": str(rel_out)})

    print(f"[l14:finalize] Indexed {len(index_records)} L/14 tracklet .npz files (expected ~9,356)", flush=True)
    if len(index_records) < 9000:
        raise RuntimeError(f"Incomplete L/14 track cache: only {len(index_records)} files found!")

    (TRACK_CACHE_L14_DIR / "track_index.json").write_text(
        json.dumps(index_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Train TrackTempoNet-L/14 (z_dim=1024, BiGRU hidden_dim=64) on CUDA GPU
    index_data = build_local_track_index(TRACK_CACHE_L14_DIR)
    torch.manual_seed(42)
    ds = TrackTempoDataset(
        ffpp_items=index_data["ffpp_train_items"],
        ffpp_pair_lookup=index_data["ffpp_train_pair_lookup"],
        dfd_items=index_data["dfd_train_items"],
        dfd_refs_by_actor=index_data["dfd_train_refs"],
        max_len=96,
        seed=42,
        samples_per_epoch=4800,
    )
    loader = DataLoader(ds, batch_size=32, shuffle=True, num_workers=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TrackTempoNet(
        z_dim=1024,
        proj_dim=64,
        hidden_dim=64,
        backbone="bigru",
        use_quality_gate=True,
        use_frame_diff=True,
        ref_dropout_prob=0.50,
    ).to(device)
    loss_fn = TempoLoss()
    epochs = 12
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    ckpt_path = V2_OUT_DIR / "track_tempo_l14_bigru.pt"
    best_score = -1.0
    best_meta: dict[str, Any] = {}
    t_train = time.time()

    for ep in range(epochs):
        model.train()
        tot_loss, steps = 0.0, 0
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            out = model(
                batch["z_cls"].to(device),
                batch["logits_bin"].to(device),
                batch["logits_type"].to(device),
                batch["q_t"].to(device),
                batch["id_feats"].to(device),
                mask=batch["mask"].to(device),
            )
            loss, _ = loss_fn(
                out,
                batch["y_frame"].to(device),
                batch["mask"].to(device),
                y_id=batch["y_id"].to(device),
                y_type=batch["y_type"].to(device),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.detach().item())
            steps += 1
        sched.step()

        model_cpu = model.to("cpu")
        val_m = evaluate_validation(
            model_cpu,
            index_data["spliced_val_items"],
            index_data["dfd_val_items"],
            index_data["dfd_val_refs"],
        )
        print(
            f"[l14_bigru] Ep {ep+1:2d}/{epochs} | loss={tot_loss/max(steps,1):.4f} | "
            f"val_F1={val_m['val_frame_f1']:.4f} | val_id_AUC={val_m['val_id_auroc']:.4f}",
            flush=True,
        )
        if val_m["score"] > best_score:
            best_score = val_m["score"]
            best_meta = {**val_m, "best_epoch": ep + 1, "train_seconds": round(time.time() - t_train, 1)}
            model_cpu.save_checkpoint(ckpt_path, meta={"variant": "l14_bigru", **best_meta})
        model.to(device)

    # Stage 4 calibration for TrackTempoNet-L/14
    calib_l14_path = V2_OUT_DIR / "calibration_params_l14.json"
    calib_l14 = calibrate_from_validation(
        ckpt_path=ckpt_path,
        npz_root=TRACK_CACHE_L14_DIR,
        out_params_path=calib_l14_path,
        out_report_dir=V2_OUT_DIR / "calib_l14_report",
    )

    # Reload best TrackTempoNet-L/14 and run full end-to-end benchmarks
    best_model, _ = TrackTempoNet.load_checkpoint(ckpt_path, map_location="cpu")
    full_eval, per_vid_scores = _evaluate_l14_benchmarks(TRACK_CACHE_L14_DIR, best_model, calib_l14)
    full_eval["training_meta"] = best_meta
    (V2_OUT_DIR / "l14_full_eval_results.json").write_text(
        json.dumps(full_eval, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (V2_OUT_DIR / "l14_test_video_scores.json").write_text(
        json.dumps(per_vid_scores, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Backup L/14 .npz cache (~1.55 GB) to Google Drive if mounted
    if backup_to_drive and DRIVE_BACKUP_DIR.is_dir():
        l14_drive_tar = DRIVE_BACKUP_DIR / "track_cache_l14_npz.tar"
        if not l14_drive_tar.is_file():
            tmp_tar = WORK_DIR / "track_cache_l14_npz.tar"
            print("[l14:backup] Archiving track_cache_l14 to Google Drive...", flush=True)
            subprocess.run(["tar", "-cf", str(tmp_tar), "-C", str(WORK_DIR), "track_cache_l14"], check=True)
            shutil.copyfile(tmp_tar, l14_drive_tar)
            tmp_tar.unlink(missing_ok=True)
            print(f"[l14:backup] Saved {l14_drive_tar} ({l14_drive_tar.stat().st_size / (1024**3):.3f} GB)", flush=True)

    # Pack lightweight transfer bundle (<3 MB; heavy filmbench40_faceguard_tracks.json excluded) for download to local workstation
    bundle_tar = WORK_DIR / "v2_cloud_results.tar.gz"
    subprocess.run(
        ["tar", "--exclude=./filmbench40_faceguard_tracks.json", "-czf", str(bundle_tar), "-C", str(V2_OUT_DIR), "."],
        check=True,
    )
    b_sha = sha256_file(bundle_tar)
    (WORK_DIR / "v2_cloud_results.receipt.json").write_text(
        json.dumps({"size_bytes": bundle_tar.stat().st_size, "sha256": b_sha}, indent=2),
        encoding="utf-8",
    )
    print(f"[l14:done] Packed {bundle_tar} ({bundle_tar.stat().st_size / 1e6:.2f} MB, sha256={b_sha})", flush=True)


_SKEL_DET_HI: YuNetDetector | None = None
_SKEL_DET_LO: YuNetDetector | None = None


def _init_skel_worker(yunet_path: str) -> None:
    global _SKEL_DET_HI, _SKEL_DET_LO
    cv2.setNumThreads(1)
    _SKEL_DET_HI = YuNetDetector(model_path=yunet_path, score_threshold=0.72, max_det_dim=256)
    _SKEL_DET_LO = YuNetDetector(model_path=yunet_path, score_threshold=0.45, max_det_dim=256)


def _crop_bbox_fallback_224(frame_bgr: np.ndarray, bbox_xywh: np.ndarray) -> np.ndarray:
    fh, fw = frame_bgr.shape[:2]
    x, y, w, h = [float(v) for v in bbox_xywh]
    cx, cy = x + 0.5 * w, y + 0.5 * h
    side = max(w, h, 16.0) * 1.35
    x1 = max(0, int(round(cx - 0.5 * side)))
    y1 = max(0, int(round(cy - 0.5 * side)))
    x2 = min(fw, max(x1 + 2, int(round(cx + 0.5 * side))))
    y2 = min(fh, max(y1 + 2, int(round(cy + 0.5 * side))))
    patch = cv2.resize(frame_bgr[y1:y2, x1:x2], (224, 224), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)


def _align_via_tight_roi(
    frame_bgr: np.ndarray,
    target_bb: np.ndarray,
    need_112: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run YuNet on a tight 2.1x ROI patch around known track bbox (~25x faster than full 720p frame)."""
    global _SKEL_DET_HI, _SKEL_DET_LO
    assert _SKEL_DET_HI is not None and _SKEL_DET_LO is not None
    fh, fw = frame_bgr.shape[:2]
    x, y, w, h = [float(v) for v in target_bb]
    cx, cy = x + 0.5 * w, y + 0.5 * h
    half = max(w, h, 24.0) * 1.05
    rx1 = max(0, int(round(cx - half)))
    ry1 = max(0, int(round(cy - half)))
    rx2 = min(fw, max(rx1 + 16, int(round(cx + half))))
    ry2 = min(fh, max(ry1 + 16, int(round(cy + half))))
    roi = frame_bgr[ry1:ry2, rx1:rx2]
    faces = _SKEL_DET_HI.detect(roi)
    if not faces:
        faces = _SKEL_DET_LO.detect(roi)
    if faces:
        local_target = np.array([x - rx1, y - ry1, w, h], dtype=np.float32)
        best_f = max(faces, key=lambda fc: bbox_iou(fc["bbox_xywh"], local_target))
        lm_global = np.asarray(best_f["landmarks_5x2"], dtype=np.float32) + np.array([rx1, ry1], dtype=np.float32)
        al = align_face_dual(frame_bgr, lm_global, return_112=need_112, return_224=True)
        return al["crop_224_rgb"], (al["crop_112_rgb"] if need_112 else None)
    c224 = _crop_bbox_fallback_224(frame_bgr, target_bb)
    c112 = cv2.resize(c224, (112, 112), interpolation=cv2.INTER_AREA) if need_112 else None
    return c224, c112


def _decode_skeleton_clip_crops(task: dict[str, Any]) -> dict[str, Any]:
    """Decode only the exact tracklet frame_indices for one clip and return aligned 224x224 RGB crops per track_id."""
    skel_p = Path(task["skel_npz"])
    vid_p = Path(task["video_path"])
    if not vid_p.is_file():
        return {"rel": task["rel"], "ok": False, "error": f"missing video {vid_p}"}

    with np.load(skel_p, allow_pickle=False) as d:
        tids = [int(x) for x in d["track_ids"]]
        fi_by_tid = {tid: d[f"t{tid}_frame_indices"].astype(np.int32) for tid in tids}
        bb_by_tid = {tid: d[f"t{tid}_bboxes"].astype(np.float32) for tid in tids}

    wanted_frames = sorted({int(f) for arr in fi_by_tid.values() for f in arr.tolist()})
    if not wanted_frames:
        return {"rel": task["rel"], "ok": False, "error": "empty frame_indices"}
    wanted_set = set(wanted_frames)
    max_f = wanted_frames[-1]

    cap = cv2.VideoCapture(str(vid_p))
    if not cap.isOpened():
        return {"rel": task["rel"], "ok": False, "error": f"open failed {vid_p}"}

    frames_by_idx: dict[int, np.ndarray] = {}
    cur = 0
    last_good_bgr: np.ndarray | None = None
    while cur <= max_f:
        ok = cap.grab()
        if not ok:
            break
        if cur in wanted_set:
            ok_d, frame = cap.retrieve()
            if ok_d and frame is not None:
                last_good_bgr = frame
                frames_by_idx[cur] = frame
        cur += 1
    cap.release()

    if last_good_bgr is None:
        return {"rel": task["rel"], "ok": False, "error": f"no decodable frames in {vid_p}"}

    need_112 = bool(task.get("need_et", False))
    crops_by_tid: dict[int, np.ndarray] = {}
    crops112_by_tid: dict[int, np.ndarray] = {}
    for tid in tids:
        fis = fi_by_tid[tid]
        bbs = bb_by_tid[tid]
        t_crops: list[np.ndarray] = []
        t_crops112: list[np.ndarray] = []
        for fnum, target_bb in zip(fis.tolist(), bbs):
            frame_bgr = frames_by_idx.get(int(fnum), last_good_bgr)
            c224, c112 = _align_via_tight_roi(frame_bgr, target_bb, need_112)
            t_crops.append(c224)
            if need_112 and c112 is not None:
                t_crops112.append(c112)
        crops_by_tid[tid] = np.stack(t_crops, axis=0).astype(np.uint8)
        if need_112:
            crops112_by_tid[tid] = np.stack(t_crops112, axis=0).astype(np.uint8)

    return {"rel": task["rel"], "ok": True, "crops_by_tid": crops_by_tid, "crops112_by_tid": crops112_by_tid}


def _reconstruct_one_spliced(spec: tuple[dict[str, Any], Path, Path]) -> str:
    rec, ffpp_root, out_mp4 = spec
    if out_mp4.is_file():
        return rec["video_id"]
    orig_p = ffpp_root / "original_sequences/youtube/c23/videos" / f"{rec['clip_stem'].split('_')[0]}.mp4"
    fake_p = ffpp_root / "manipulated_sequences" / rec["method"] / "c23/videos" / f"{rec['clip_stem']}.mp4"
    orig_frames, fps = _read_all_frames(orig_p)
    fake_frames, _ = _read_all_frames(fake_p)
    n = min(len(orig_frames), len(fake_frames))
    orig_frames, fake_frames = orig_frames[:n], fake_frames[:n]
    s = max(0, int(rec["start_frame"]) - 2)
    e = min(n - 1, int(rec["end_frame"]) + 2)
    weights = _cosine_weights(n, s, e, fade=5)
    out_frames = []
    for idx in range(n):
        w = float(weights[idx])
        if w <= 0.0:
            out_frames.append(orig_frames[idx])
        elif w >= 1.0:
            out_frames.append(fake_frames[idx])
        else:
            out_frames.append(cv2.addWeighted(orig_frames[idx], 1.0 - w, fake_frames[idx], w, 0.0))
    _write_h264(out_frames, out_mp4, fps=fps)
    return rec["video_id"]


def step_direct_all_in_one() -> None:
    """Self-contained Colab GPU pipeline without interactive DriveFS OAuth:
    1. Unpacks uploaded `track_skeleton_no_z.tar.gz` & `case_2_and_4_presets.tar.gz`.
    2. Downloads FF++ c23, Google DFD c23, and Celeb-DF-v2 directly on Colab 5 Gbps network.
    3. Reconstructs exact 65 val + 115 test pixel-spliced `.mp4` clips from `spliced_manifest.json`.
    4. Runs Stage 1 (`Exp 6 DefakerOne2` on all 319 full-frame `.mp4` videos + `FilmBench 40` tracks).
    5. Runs Stage 2 (12-core aligned 224x224 crop decoding -> GPU `GenD-CLIP ViT-L/14` across all 9,356 clips).
    6. Runs Stage 3 (`TrackTempoNet-L/14` training, Stage 4 calibration, Exp 2/3/4/5/6 evaluation, bundle export).
    """
    from concurrent.futures import ThreadPoolExecutor
    import multiprocessing as mp

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    V2_OUT_DIR.mkdir(parents=True, exist_ok=True)
    TRACK_CACHE_L14_DIR.mkdir(parents=True, exist_ok=True)

    skel_dir = WORK_DIR / "track_skeleton"
    if not (skel_dir / "track_index.json").is_file():
        skel_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xzf", "/content/track_skeleton_no_z.tar.gz", "-C", str(skel_dir)], check=True)
    if not (WORK_DIR / "presets/case_2/source.mp4").is_file():
        subprocess.run(["tar", "-xzf", "/content/case_2_and_4_presets.tar.gz", "-C", str(WORK_DIR)], check=True)

    datasets_dir = Path("/content/datasets")
    print(f"[direct] Downloading FF++, DFD, and Celeb-DF-v2 on Colab network (free={_disk_free_gb():.1f} GB)...", flush=True)
    download_ffpp_and_dfd(datasets_dir)
    download_celebdf_v2(datasets_dir)

    # Reconstruct exact 65 val + 115 test spliced .mp4 videos
    spliced_manifest_src = REPO_ROOT / "outputs/exp2_temporal_loc/spliced_manifest.json"
    spliced_dir = WORK_DIR / "spliced"
    spliced_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(spliced_manifest_src, spliced_dir / "spliced_manifest.json")
    spliced_data = json.loads(spliced_manifest_src.read_text(encoding="utf-8"))
    splice_specs = []
    for sp in ("val", "test"):
        for rec in spliced_data[sp]:
            out_mp4 = spliced_dir / sp / f"{rec['video_id']}.mp4"
            splice_specs.append((rec, datasets_dir / "FaceForensics++", out_mp4))
    # Also copy case_2/source.mp4 to preset_case2_spliced_20s.mp4
    shutil.copy2(WORK_DIR / "presets/case_2/source.mp4", spliced_dir / "preset_case2_spliced_20s.mp4")

    print(f"[direct] Reconstructing {len(splice_specs)} pixel-spliced .mp4 clips...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_reconstruct_one_spliced, splice_specs))
    print("[direct] All spliced .mp4 clips ready! Running Stage 1 (Exp 6 DefakerOne2)...", flush=True)

    # Run Stage 1 (keep spliced dir for Stage 2 L/14 extraction!)
    step_exp6_defaker(require_drive=False)

    # Stage 2: Populate L/14 z_cls, logits_bin, logits_type for all 9,356 skeleton clips
    step_resume_fast_l14()


def step_resume_fast_l14() -> None:
    """Fast ROI-aligned L/14 feature extraction resuming cleanly from already-written track_cache_l14 .npz files."""
    import multiprocessing as mp

    skel_dir = WORK_DIR / "track_skeleton"
    spliced_dir = WORK_DIR / "spliced"
    et_dir = WORK_DIR / "et_only"
    TRACK_CACHE_L14_DIR.mkdir(parents=True, exist_ok=True)

    # Remove any partial .npz modified within last 4s from an interrupted worker
    now_ts = time.time()
    for p in TRACK_CACHE_L14_DIR.rglob("*.npz"):
        if now_ts - p.stat().st_mtime < 4.0:
            p.unlink(missing_ok=True)

    records = json.loads((skel_dir / "track_index.json").read_text(encoding="utf-8"))
    tasks = []
    already_done = 0
    for r in records:
        rel = r["track_npz"].replace("\\", "/")
        dst_p = TRACK_CACHE_L14_DIR / rel
        if dst_p.is_file() and dst_p.stat().st_size > 256:
            already_done += 1
            continue
        skel_p = skel_dir / rel
        if not skel_p.is_file():
            continue
        vp = Path(r["video_path"])
        if not vp.is_file() and r["dataset"] == "spliced":
            vp = spliced_dir / r["split"] / f"{r['video_id']}.mp4"
        elif not vp.is_file() and r["dataset"] == "preset_case2":
            vp = WORK_DIR / "presets/case_2/source.mp4"
        et_p = et_dir / rel
        need_et = (r["dataset"] in ("dfd", "celebdf", "preset_case2")) and (not et_p.is_file())
        tasks.append({
            "rel": rel,
            "skel_npz": str(skel_p),
            "video_path": str(vp),
            "need_et": need_et,
        })

    print(
        f"[fast:l14] Already cached: {already_done} clips | Remaining: {len(tasks)} clips "
        f"(et_only_dir={et_dir.is_dir()})",
        flush=True,
    )
    if tasks:
        os.environ["HF_HOME"] = "/content/cache/hf_cache"
        gend_l14 = GenDCLIP(backbone_name="openai/clip-vit-large-patch14", mode="gend").to("cuda")
        gend_l14.load_delta_checkpoint(REPO_ROOT / "models/gend_clip/gend_l14_sym_delta.pt", map_location="cuda")
        gend_l14.eval()
        arc_gpu = ArcFaceEmbedder(onnx_path=WEIGHTS_DIR / "w600k_r50.onnx") if any(t["need_et"] for t in tasks) else None

        ctx = mp.get_context("spawn")
        workers = min(12, max(4, (os.cpu_count() or 8)))
        t_l14 = time.time()
        done_cnt = 0
        with ctx.Pool(processes=workers, initializer=_init_skel_worker, initargs=(str(YUNET_ONNX_PATH),)) as pool:
            for res in pool.imap_unordered(_decode_skeleton_clip_crops, tasks, chunksize=16):
                done_cnt += 1
                if not res["ok"]:
                    print(f"[fast:l14] WARN {res['rel']}: {res.get('error')}", flush=True)
                    continue
                rel = res["rel"]
                skel_p = skel_dir / rel
                dst_p = TRACK_CACHE_L14_DIR / rel
                et_p = et_dir / rel
                crops_by_tid: dict[int, np.ndarray] = res["crops_by_tid"]
                crops112_by_tid: dict[int, np.ndarray] = res.get("crops112_by_tid", {})

                tids_order = sorted(crops_by_tid.keys())
                lengths = [len(crops_by_tid[tid]) for tid in tids_order]
                concat_crops = np.concatenate([crops_by_tid[tid] for tid in tids_order], axis=0)
                z_all, lb_all, lt_all = _infer_gend_crops(gend_l14, concat_crops, device="cuda", batch_size=256)

                et_all = None
                if crops112_by_tid and arc_gpu is not None:
                    concat_112 = np.concatenate([crops112_by_tid[tid] for tid in tids_order], axis=0)
                    et_all = arc_gpu.embed_crops(concat_112, batch_size=256).astype(np.float16)

                with np.load(skel_p, allow_pickle=False) as d:
                    payload = {k: d[k] for k in d.files}
                if et_p.is_file():
                    with np.load(et_p, allow_pickle=False) as ed:
                        for ek in ed.files:
                            payload[ek] = ed[ek]

                offset = 0
                for tid, ln in zip(tids_order, lengths):
                    p = f"t{tid}_"
                    payload[p + "z_cls"] = z_all[offset : offset + ln]
                    payload[p + "logits_bin"] = lb_all[offset : offset + ln].astype(np.float32)
                    payload[p + "logits_type"] = lt_all[offset : offset + ln].astype(np.float32)
                    if et_all is not None:
                        payload[p + "e_t"] = et_all[offset : offset + ln]
                    offset += ln

                dst_p.parent.mkdir(parents=True, exist_ok=True)
                np.savez(dst_p, **payload)
                if done_cnt % 500 == 0 or done_cnt == len(tasks):
                    rate = done_cnt / max(time.time() - t_l14, 1e-3)
                    print(f"[fast:l14] {done_cnt}/{len(tasks)} clips ({rate:.1f} clips/s)", flush=True)

        del gend_l14
        torch.cuda.empty_cache()

    print("[fast:l14] Feature extraction complete! Proceeding to TrackTempoNet-L/14 training & evaluation...", flush=True)
    step_finalize_l14_and_train(backup_to_drive=False)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--step",
        required=True,
        choices=("exp6_defaker", "extract_l14_vol", "finalize_l14_and_train", "direct_all_in_one", "resume_fast_l14"),
    )
    p.add_argument("--volume", type=str, default="")
    args = p.parse_args()

    if args.step == "exp6_defaker":
        step_exp6_defaker(require_drive=True)
    elif args.step == "extract_l14_vol":
        if not args.volume:
            raise ValueError("--volume required for extract_l14_vol")
        step_extract_l14_vol(args.volume)
    elif args.step == "finalize_l14_and_train":
        step_finalize_l14_and_train(backup_to_drive=True)
    elif args.step == "direct_all_in_one":
        step_direct_all_in_one()
    elif args.step == "resume_fast_l14":
        step_resume_fast_l14()


if __name__ == "__main__":
    main()
