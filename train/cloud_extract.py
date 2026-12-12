"""12-core parallel video decoding, YuNet + dual alignment + 6D quality + ArcFace + Tracker on Colab A100."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from data_tools.splits import (
    get_ffpp_clip_split_map,
    parse_celebdf_relpath,
    parse_dfd_filename,
    parse_ffpp_identity,
)
from src.config import YUNET_DEFAULT_SCORE_THRESHOLD, YUNET_ONNX_PATH
from src.perception.align import align_face_dual
from src.perception.arcface import ArcFaceEmbedder
from src.perception.detector import YuNetDetector
from src.perception.quality import compute_quality_6d
from src.perception.tracker import FaceTracker, bbox_iou

_WORKER_DET: Optional[YuNetDetector] = None
_WORKER_DET_LOW: Optional[YuNetDetector] = None


def _init_worker(yunet_path: str, score_thresh: float) -> None:
    global _WORKER_DET, _WORKER_DET_LOW
    cv2.setNumThreads(1)
    _WORKER_DET = YuNetDetector(model_path=yunet_path, score_threshold=score_thresh, max_det_dim=720)
    _WORKER_DET_LOW = YuNetDetector(model_path=yunet_path, score_threshold=0.55, max_det_dim=720)


def _sample_indices(total_frames: int, mode: str, fps: float) -> np.ndarray:
    if total_frames <= 0:
        return np.zeros((0,), dtype=np.int32)
    if mode == "full":
        return np.arange(total_frames, dtype=np.int32)
    if mode == "10fps":
        step = max(int(round(fps / 10.0)), 1)
        idx = np.arange(0, total_frames, step, dtype=np.int32)
        if len(idx) > 220:
            idx = np.linspace(0, total_frames - 1, 220, dtype=np.int32)
        return idx
    if mode == "uniform64":
        n = min(64, total_frames)
        return np.linspace(0, total_frames - 1, n, dtype=np.int32)
    if mode == "uniform32":
        n = min(32, total_frames)
        return np.linspace(0, total_frames - 1, n, dtype=np.int32)
    raise ValueError(f"Unknown sampling mode: {mode}")


def _decode_and_detect_video(task: dict[str, Any]) -> dict[str, Any]:
    """Decode one video (plus optional synchronized original for multi-face fg/bg disambiguation)."""
    global _WORKER_DET
    assert _WORKER_DET is not None

    vid_path = Path(task["video_path"])
    out_npz = Path(task["out_npz"])
    if out_npz.is_file():
        return {"video_id": task["video_id"], "status": "skipped", "out_npz": str(out_npz)}

    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        return {"video_id": task["video_id"], "status": "failed", "error": f"open failed: {vid_path}"}

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    orig_cap = None
    orig_total = total
    if task.get("orig_path") and Path(task["orig_path"]).is_file():
        orig_cap = cv2.VideoCapture(str(task["orig_path"]))
        if orig_cap.isOpened():
            orig_total = int(orig_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        else:
            orig_cap.release()
            orig_cap = None

    effective_total = min(total, orig_total) if orig_cap is not None else total
    sample_idx = _sample_indices(effective_total, task["sample_mode"], fps)
    sample_set = set(sample_idx.tolist())

    det_frames: list[int] = []
    det_bboxes: list[np.ndarray] = []
    det_landmarks: list[np.ndarray] = []
    det_scores: list[float] = []
    det_q6d: list[np.ndarray] = []
    det_112: list[np.ndarray] = []
    det_224: list[np.ndarray] = []
    det_fg_mae: list[float] = []

    max_f = int(sample_idx[-1]) if len(sample_idx) > 0 else -1
    cur = 0
    while cur <= max_f:
        ok = cap.grab()
        if not ok:
            break
        ok_o = orig_cap.grab() if orig_cap is not None else False

        if cur in sample_set:
            ok_dec, frame = cap.retrieve()
            if not ok_dec:
                cur += 1
                continue
            orig_frame = None
            if ok_o and orig_cap is not None:
                ok_od, orig_frame = orig_cap.retrieve()
                if not ok_od:
                    orig_frame = None

            faces = _WORKER_DET.detect(frame)
            if not faces and task.get("allow_low_thresh_fallback", True) and _WORKER_DET_LOW is not None:
                faces = _WORKER_DET_LOW.detect(frame)

            for f in faces:
                aligned = align_face_dual(frame, f["landmarks_5x2"], return_112=True, return_224=True)
                q6 = compute_quality_6d(
                    bbox_xywh=f["bbox_xywh"],
                    frame_wh=(fw, fh),
                    det_score=f["det_score"],
                    crop_112_rgb=aligned["crop_112_rgb"],
                    landmarks_5x2=f["landmarks_5x2"],
                    lstsq_residual=aligned["lstsq_residual"],
                )
                mae = -1.0
                if orig_frame is not None and orig_frame.shape == frame.shape:
                    x, y, bw, bh = [int(round(v)) for v in f["bbox_xywh"]]
                    x1, y1 = max(0, x), max(0, y)
                    x2, y2 = min(fw, x + bw), min(fh, y + bh)
                    if x2 > x1 + 4 and y2 > y1 + 4:
                        diff = np.abs(
                            frame[y1:y2, x1:x2].astype(np.float32)
                            - orig_frame[y1:y2, x1:x2].astype(np.float32)
                        )
                        mae = float(diff.mean())

                det_frames.append(cur)
                det_bboxes.append(f["bbox_xywh"])
                det_landmarks.append(f["landmarks_5x2"])
                det_scores.append(f["det_score"])
                det_q6d.append(q6)
                det_112.append(aligned["crop_112_rgb"])
                det_224.append(aligned["crop_224_rgb"])
                det_fg_mae.append(mae)
        cur += 1

    cap.release()
    if orig_cap is not None:
        orig_cap.release()

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_suffix(".tmp.npz")
    if len(det_frames) == 0:
        np.savez_compressed(
            tmp_npz,
            fps=np.float32(fps),
            total_frames=np.int32(total),
            frame_wh=np.int32([fw, fh]),
            frame_indices=np.zeros((0,), dtype=np.int32),
            bboxes=np.zeros((0, 4), dtype=np.float32),
            landmarks=np.zeros((0, 5, 2), dtype=np.float32),
            det_scores=np.zeros((0,), dtype=np.float32),
            q_t=np.zeros((0, 6), dtype=np.float32),
            fg_mae=np.zeros((0,), dtype=np.float32),
            crops_112=np.zeros((0, 112, 112, 3), dtype=np.uint8),
            crops_224=np.zeros((0, 224, 224, 3), dtype=np.uint8),
        )
    else:
        np.savez_compressed(
            tmp_npz,
            fps=np.float32(fps),
            total_frames=np.int32(total),
            frame_wh=np.int32([fw, fh]),
            frame_indices=np.asarray(det_frames, dtype=np.int32),
            bboxes=np.stack(det_bboxes).astype(np.float32),
            landmarks=np.stack(det_landmarks).astype(np.float32),
            det_scores=np.asarray(det_scores, dtype=np.float32),
            q_t=np.stack(det_q6d).astype(np.float32),
            fg_mae=np.asarray(det_fg_mae, dtype=np.float32),
            crops_112=np.stack(det_112).astype(np.uint8),
            crops_224=np.stack(det_224).astype(np.uint8),
        )
    tmp_npz.replace(out_npz)
    return {"video_id": task["video_id"], "status": "ok", "faces": len(det_frames), "out_npz": str(out_npz)}


def build_extraction_tasks(
    datasets_dir: Path,
    spliced_manifest: dict,
    raw_cache_dir: Path,
) -> list[dict[str, Any]]:
    """Build unified extraction task list across FF++, FaceShifter, Spliced, DFD, and Celeb-DF-v2."""
    tasks: list[dict[str, Any]] = []
    ffpp_root = datasets_dir / "FaceForensics++"
    clip_split = get_ffpp_clip_split_map()

    # 1. FF++ original (1,000)
    for p in sorted((ffpp_root / "original_sequences/youtube/c23/videos").glob("*.mp4")):
        sp = clip_split.get(p.stem, "unknown")
        if sp not in ("train", "val", "test"):
            continue
        mode = "uniform32" if sp == "train" else "10fps"
        tasks.append({
            "dataset": "ffpp",
            "split": sp,
            "method": "original",
            "clip": p.stem,
            "video_id": f"ffpp_original_{p.stem}",
            "video_path": str(p),
            "orig_path": None,
            "sample_mode": mode,
            "out_npz": str(raw_cache_dir / "ffpp" / sp / f"original__{p.stem}.npz"),
        })

    # 2. FF++ 4 manipulated methods + FaceShifter test
    for method in ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"):
        vdir = ffpp_root / "manipulated_sequences" / method / "c23" / "videos"
        if not vdir.is_dir():
            continue
        for p in sorted(vdir.glob("*.mp4")):
            sp = clip_split.get(p.stem, "unknown")
            if method == "FaceShifter" and sp != "test":
                continue
            if sp not in ("train", "val", "test"):
                continue
            orig_p = ffpp_root / "original_sequences/youtube/c23/videos" / f"{p.stem.split('_')[0]}.mp4"
            mode = "uniform32" if sp == "train" else "10fps"
            tasks.append({
                "dataset": "ffpp",
                "split": sp,
                "method": method,
                "clip": p.stem,
                "video_id": f"ffpp_{method}_{p.stem}",
                "video_path": str(p),
                "orig_path": str(orig_p) if orig_p.is_file() else None,
                "sample_mode": mode,
                "out_npz": str(raw_cache_dir / "ffpp" / sp / f"{method}__{p.stem}.npz"),
            })

    # 3. Pixel-spliced val/test + Preset Case 2
    for sp in ("val", "test"):
        for rec in spliced_manifest.get(sp, []):
            tasks.append({
                "dataset": "spliced",
                "split": sp,
                "method": rec["method"],
                "clip": rec["clip_stem"],
                "video_id": rec["video_id"],
                "video_path": rec["video_path"],
                "orig_path": None,
                "sample_mode": "10fps",
                "spliced_meta": rec,
                "out_npz": str(raw_cache_dir / "spliced" / sp / f"{rec['video_id']}.npz"),
            })
    if spliced_manifest.get("preset_case2"):
        rec = spliced_manifest["preset_case2"]
        tasks.append({
            "dataset": "preset_case2",
            "split": "preset",
            "method": rec["method"],
            "clip": rec["clip_stem"],
            "video_id": "preset_case2_spliced_20s",
            "video_path": rec["video_path"],
            "orig_path": None,
            "sample_mode": "full",
            "spliced_meta": rec,
            "out_npz": str(raw_cache_dir / "presets" / "preset_case2_spliced_20s.npz"),
        })

    # 4. Google DFD (363 real + 3,068 fake)
    dfd_root = datasets_dir / "DFD"
    for p in sorted((dfd_root / "original_sequences/actors/c23/videos").glob("*.mp4")):
        info = parse_dfd_filename(p.stem)
        tasks.append({
            "dataset": "dfd",
            "split": info["split"],
            "method": "DFD_real",
            "clip": p.stem,
            "video_id": f"dfd_real_{p.stem}",
            "video_path": str(p),
            "orig_path": None,
            "sample_mode": "uniform32",
            "out_npz": str(raw_cache_dir / "dfd" / info["split"] / f"real__{p.stem}.npz"),
        })
    for p in sorted((dfd_root / "manipulated_sequences/DeepFakeDetection/c23/videos").glob("*.mp4")):
        info = parse_dfd_filename(p.stem)
        tasks.append({
            "dataset": "dfd",
            "split": info["split"],
            "method": "DFD_fake",
            "clip": p.stem,
            "video_id": f"dfd_fake_{p.stem}",
            "video_path": str(p),
            "orig_path": None,
            "sample_mode": "uniform32",
            "out_npz": str(raw_cache_dir / "dfd" / info["split"] / f"fake__{p.stem}.npz"),
        })

    # 5. Celeb-DF-v2: 518 official test clips + all Celeb-real (590) for cross-interview reference
    celeb_root = datasets_dir / "Celeb-DF-v2"
    seen_celeb: set[str] = set()
    test_list = celeb_root / "List_of_testing_videos.txt"
    for ln in test_list.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        lbl_str, rel = ln.split(None, 1)
        rel = rel.strip().replace("\\", "/")
        seen_celeb.add(rel)
        p = celeb_root / rel
        if not p.is_file():
            continue
        tasks.append({
            "dataset": "celebdf",
            "split": "test518",
            "method": "CelebDF_real" if int(lbl_str) == 1 else "CelebDF_fake",
            "clip": rel,
            "video_id": f"celeb_test_{p.stem}",
            "video_path": str(p),
            "orig_path": None,
            "sample_mode": "uniform64",
            "celeb_label": 0 if int(lbl_str) == 1 else 1,  # CelebDF txt: 1=real, 0=fake -> our convention: 0=real, 1=fake
            "out_npz": str(raw_cache_dir / "celebdf" / "test518" / f"{p.parent.name}__{p.stem}.npz"),
        })

    for p in sorted((celeb_root / "Celeb-real").glob("*.mp4")):
        rel = f"Celeb-real/{p.name}"
        if rel in seen_celeb:
            continue
        tasks.append({
            "dataset": "celebdf",
            "split": "ref_only",
            "method": "CelebDF_real",
            "clip": rel,
            "video_id": f"celeb_ref_{p.stem}",
            "video_path": str(p),
            "orig_path": None,
            "sample_mode": "uniform32",
            "celeb_label": 0,
            "out_npz": str(raw_cache_dir / "celebdf" / "ref_only" / f"Celeb-real__{p.stem}.npz"),
        })

    return tasks


def run_parallel_extraction(
    tasks: list[dict[str, Any]],
    yunet_path: Path,
    arcface_onnx: Path,
    manifest_out: Path,
    workers: int = 12,
) -> list[dict[str, Any]]:
    """Run 12-core YuNet extraction, then GPU ArcFace + Hungarian tracking over all raw npz."""
    todo = [t for t in tasks if not Path(t["out_npz"]).is_file()]
    print(f"[extract] Total tasks={len(tasks)}, pending YuNet decode={len(todo)}", flush=True)
    if todo:
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=workers,
            initializer=_init_worker,
            initargs=(str(yunet_path), YUNET_DEFAULT_SCORE_THRESHOLD),
        ) as pool:
            done = 0
            for res in pool.imap_unordered(_decode_and_detect_video, todo, chunksize=8):
                done += 1
                if res["status"] == "failed":
                    print(f"[extract] WARN {res['video_id']}: {res.get('error')}", flush=True)
                if done % 500 == 0 or done == len(todo):
                    print(f"[extract] YuNet decoded {done}/{len(todo)}", flush=True)

    # Second pass: compute ArcFace embeddings + track IDs on GPU & save to lightweight .track.npz sidecar
    print("[extract] Running GPU ArcFace + FaceTracker across extracted clips...", flush=True)
    arc = ArcFaceEmbedder(onnx_path=arcface_onnx)
    enriched_records: list[dict[str, Any]] = []
    for idx, t in enumerate(tasks):
        npz_p = Path(t["out_npz"])
        if not npz_p.is_file():
            continue
        sidecar_p = npz_p.with_suffix(".track.npz")
        if sidecar_p.is_file():
            with np.load(sidecar_p, allow_pickle=False) as sd:
                n_det = int(len(sd["track_ids"]))
            enriched_records.append({**t, "faces": n_det, "track_sidecar": str(sidecar_p)})
            continue

        with np.load(npz_p, allow_pickle=False) as d:
            fi = d["frame_indices"]
            n_det = len(fi)
            if n_det == 0:
                np.savez(
                    sidecar_p,
                    e_t=np.zeros((0, 512), dtype=np.float16),
                    track_ids=np.zeros((0,), dtype=np.int32),
                    is_foreground=np.zeros((0,), dtype=bool),
                )
                enriched_records.append({**t, "faces": 0, "track_sidecar": str(sidecar_p)})
                continue
            crops_112 = d["crops_112"]
            fps = float(d["fps"])
            bboxes = d["bboxes"]
            landmarks = d["landmarks"]
            det_scores = d["det_scores"]
            q_t = d["q_t"]
            fg_mae = d["fg_mae"]

        embs = arc.embed_crops(crops_112, batch_size=128)
        tracker = FaceTracker(fps=fps, max_age_sec=1.5)
        track_ids = np.zeros((n_det,), dtype=np.int32)

        unique_frames = np.unique(fi)
        for f_num in unique_frames:
            idxs = np.where(fi == f_num)[0]
            dets = [
                {
                    "bbox_xywh": bboxes[k],
                    "landmarks_5x2": landmarks[k],
                    "det_score": float(det_scores[k]),
                    "quality_6d": q_t[k],
                }
                for k in idxs
            ]
            tids = tracker.step(int(f_num), float(f_num) / max(fps, 1.0), dets, embs[idxs])
            for k, tid in zip(idxs, tids):
                track_ids[k] = tid

        is_fg = np.ones((n_det,), dtype=bool)
        if t["dataset"] == "ffpp" and t["method"] != "original" and np.any(fg_mae >= 0):
            for f_num in unique_frames:
                idxs = np.where(fi == f_num)[0]
                if len(idxs) > 1:
                    maes = fg_mae[idxs]
                    best_k = idxs[int(np.argmax(maes))]
                    if fg_mae[best_k] >= 3.0:
                        for k in idxs:
                            is_fg[k] = bool(k == best_k or fg_mae[k] >= 3.5)
        else:
            tracks = tracker.finalize(min_length=1)
            if tracks:
                main_tid = tracks[0].track_id
                is_fg = track_ids == main_tid

        np.savez(
            sidecar_p,
            e_t=embs.astype(np.float16),
            track_ids=track_ids,
            is_foreground=is_fg,
        )

        enriched_records.append({**t, "faces": int(n_det), "track_sidecar": str(sidecar_p)})
        if (idx + 1) % 1000 == 0 or (idx + 1) == len(tasks):
            print(f"[extract] ArcFace+Track {idx + 1}/{len(tasks)}", flush=True)

    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(enriched_records, indent=2, ensure_ascii=False), encoding="utf-8")
    return enriched_records
