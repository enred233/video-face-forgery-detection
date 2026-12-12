"""Export GenD-CLIP ViT-B/16 ONNX, compact .npz tracklet caches, 4 presets, and Tab-2 gallery."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

from data_tools.splits import parse_celebdf_relpath
from src.config import CLIP_MEAN, CLIP_STD, YUNET_ONNX_PATH
from src.models.explain import compute_forgery_heatmap, overlay_heatmap_on_face
from src.models.gend_clip import GenDCLIP
from src.perception.align import align_face_dual
from src.perception.arcface import ArcFaceEmbedder
from src.perception.detector import YuNetDetector
from src.perception.quality import compute_quality_6d
from src.perception.tracker import FaceTracker
from train.cloud_train_gend import DeepfakeBenchB4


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


@torch.inference_mode()
def _infer_b4_crops(
    b4: DeepfakeBenchB4,
    crops_224: np.ndarray,
    device: str,
    batch_size: int = 128,
) -> np.ndarray:
    if len(crops_224) == 0:
        return np.zeros((0,), dtype=np.float32)
    probs = []
    for s in range(0, len(crops_224), batch_size):
        x = torch.from_numpy(crops_224[s : s + batch_size]).to(device, non_blocking=True).permute(0, 3, 1, 2).float()
        x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
        x = x / 127.5 - 1.0
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            logits = b4(x)
        probs.append(F.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(probs, axis=0).astype(np.float32)


def export_gend_onnx_and_verify(delta_ckpt: Path, onnx_out: Path, device: str = "cpu") -> float:
    model = GenDCLIP(backbone_name="openai/clip-vit-base-patch16", mode="gend")
    model.load_delta_checkpoint(delta_ckpt, map_location="cpu")
    model.eval()
    model.export_onnx(onnx_out, opset=17)

    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    dummy = np.random.default_rng(0).standard_normal((2, 3, 224, 224)).astype(np.float32)
    with torch.no_grad():
        pt = model(torch.from_numpy(dummy))
    oz, ob, ot = sess.run(None, {"pixel_values": dummy})
    max_diff = max(
        float(np.abs(pt["z_cls"].numpy() - oz).max()),
        float(np.abs(pt["logits_bin"].numpy() - ob).max()),
        float(np.abs(pt["logits_type"].numpy() - ot).max()),
    )
    print(f"[onnx] Exported {onnx_out} ({onnx_out.stat().st_size / 1e6:.1f} MB), max diff = {max_diff:.2e}", flush=True)
    if max_diff > 1e-3:
        raise RuntimeError(f"ONNX parity check failed: diff={max_diff}")
    return max_diff


def export_tracklet_npz_caches(
    manifest: list[dict[str, Any]],
    delta_ckpt: Path,
    track_cache_dir: Path,
    device: str = "cuda",
) -> list[dict[str, Any]]:
    """Convert raw decoded crops into compact .npz tracklet feature caches."""
    model = GenDCLIP(backbone_name="openai/clip-vit-base-patch16", mode="gend").to(device)
    model.load_delta_checkpoint(delta_ckpt, map_location=device)
    model.eval()

    index_records: list[dict[str, Any]] = []
    for idx, m in enumerate(manifest):
        raw_p = Path(m["out_npz"])
        if not raw_p.is_file():
            continue
        rel_out = Path(m["dataset"]) / m["split"] / f"{Path(m['out_npz']).stem}.npz"
        dst_p = track_cache_dir / rel_out
        if dst_p.is_file():
            index_records.append({**m, "track_npz": str(rel_out)})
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

        sidecar_p = raw_p.with_suffix(".track.npz")
        if sidecar_p.is_file():
            with np.load(sidecar_p, allow_pickle=False) as sd:
                e_t = sd["e_t"].astype(np.float32)
                track_ids = sd["track_ids"]
                is_fg = sd["is_foreground"]
        else:
            continue

        z_cls, logits_bin, logits_type = _infer_gend_crops(model, crops_224, device=device)

        # Pack per-tracklet arrays
        unique_tids = np.unique(track_ids)
        keep_tids = []
        track_arrays: dict[str, np.ndarray] = {}
        keep_full_e = m["dataset"] in ("dfd", "celebdf", "preset_case2")

        for tid in unique_tids:
            sel = np.where(track_ids == tid)[0]
            if len(sel) < 3:
                continue
            # Sort chronologically
            order = np.argsort(fi[sel])
            sel = sel[order]
            t_fi = fi[sel]
            t_e = e_t[sel]
            # L2 normalize & compute id_jitter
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
            track_arrays[prefix + "z_cls"] = z_cls[sel]  # float16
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
        index_records.append({**m, "track_npz": str(rel_out), "num_tracks": len(keep_tids)})

        if (idx + 1) % 1000 == 0 or (idx + 1) == len(manifest):
            print(f"[export_cache] {idx + 1}/{len(manifest)} clips packed", flush=True)

    (track_cache_dir / "track_index.json").write_text(
        json.dumps(index_records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return index_records


def _extract_full_30fps_clip(
    video_path: Path,
    out_npz: Path,
    gend_model: GenDCLIP,
    b4_model: DeepfakeBenchB4,
    arc: ArcFaceEmbedder,
    yunet: YuNetDetector,
    device: str = "cuda",
) -> None:
    """Extract full-FPS YuNet + ArcFace + GenD-CLIP + Baseline0 B4 scores for preset cases."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames_idx, bboxes, q6s, crops112, crops224, det_scores = [], [], [], [], [], []
    fidx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        faces = yunet.detect(frame)
        for f in faces:
            al = align_face_dual(frame, f["landmarks_5x2"], return_112=True, return_224=True)
            q6 = compute_quality_6d(
                f["bbox_xywh"], (fw, fh), f["det_score"], al["crop_112_rgb"], f["landmarks_5x2"], al["lstsq_residual"]
            )
            frames_idx.append(fidx)
            bboxes.append(f["bbox_xywh"])
            q6s.append(q6)
            crops112.append(al["crop_112_rgb"])
            crops224.append(al["crop_224_rgb"])
            det_scores.append(f["det_score"])
        fidx += 1
    cap.release()

    if not frames_idx:
        return
    c112 = np.stack(crops112)
    c224 = np.stack(crops224)
    fi_arr = np.asarray(frames_idx, dtype=np.int32)
    bb_arr = np.stack(bboxes).astype(np.float32)
    q_arr = np.stack(q6s).astype(np.float32)

    embs = arc.embed_crops(c112, batch_size=128)
    z_cls, logits_bin, logits_type = _infer_gend_crops(gend_model, c224, device=device)
    b4_probs = _infer_b4_crops(b4_model, c224, device=device)

    tracker = FaceTracker(fps=fps, max_age_sec=1.5)
    tids = np.zeros((len(fi_arr),), dtype=np.int32)
    for fnum in np.unique(fi_arr):
        idxs = np.where(fi_arr == fnum)[0]
        dets = [
            {
                "bbox_xywh": bb_arr[k],
                "landmarks_5x2": np.zeros((5, 2), dtype=np.float32),
                "det_score": float(det_scores[k]),
                "quality_6d": q_arr[k],
            }
            for k in idxs
        ]
        assigned = tracker.step(int(fnum), float(fnum) / max(fps, 1.0), dets, embs[idxs])
        for k, tid in zip(idxs, assigned):
            tids[k] = tid

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        fps=np.float32(fps),
        total_frames=np.int32(fidx),
        frame_wh=np.int32([fw, fh]),
        frame_indices=fi_arr,
        bboxes=bb_arr,
        q_t=q_arr,
        e_t=embs.astype(np.float16),
        z_cls=z_cls,
        logits_bin=logits_bin,
        logits_type=logits_type,
        b4_probs=b4_probs,
        track_ids=tids,
    )

    # Compute Grad-Attention heatmap on the highest-risk face crop
    probs = torch.softmax(torch.from_numpy(logits_bin), dim=-1)[:, 1].numpy()
    peak_i = int(np.argmax(probs))
    peak_rgb = c224[peak_i]
    hm = compute_forgery_heatmap(gend_model, peak_rgb, device=device, target_class=1)
    overlay = overlay_heatmap_on_face(peak_rgb, hm, alpha=0.45)
    cv2.imwrite(str(out_npz.parent / "peak_face_224.png"), cv2.cvtColor(peak_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_npz.parent / "heatmap_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


def _save_face_ref_jpg(video_path: Path, out_jpg: Path, yunet: YuNetDetector, frame_frac: float = 0.25) -> bool:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for frac in (frame_frac, 0.5, 0.15, 0.75):
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(max(int(n * frac), 0), max(n - 1, 0)))
        ok, frame = cap.read()
        if not ok:
            continue
        faces = yunet.detect(frame)
        if faces:
            largest = max(faces, key=lambda f: float(f["bbox_xywh"][2] * f["bbox_xywh"][3]))
            x, y, w, h = [float(v) for v in largest["bbox_xywh"]]
            cx, cy = x + w * 0.5, y + h * 0.5
            side = max(w, h) * 1.6
            fh, fw = frame.shape[:2]
            x1 = max(0, int(round(cx - side * 0.5)))
            y1 = max(0, int(round(cy - side * 0.5)))
            x2 = min(fw, int(round(cx + side * 0.5)))
            y2 = min(fh, int(round(cy + side * 0.5)))
            crop = cv2.resize(frame[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_AREA)
            out_jpg.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_jpg), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            cap.release()
            return True
    cap.release()
    return False


def build_presets_and_gallery(
    datasets_dir: Path,
    spliced_manifest: dict,
    delta_ckpt: Path,
    weights_dir: Path,
    presets_out: Path,
    gallery_out: Path,
    device: str = "cuda",
) -> dict[str, Any]:
    """Prepare the 4 defense preset assets (with 30fps features + refs) & 20-celeb Tab 2 gallery."""
    gend = GenDCLIP(backbone_name="openai/clip-vit-base-patch16", mode="gend").to(device)
    gend.load_delta_checkpoint(delta_ckpt, map_location=device)
    gend.eval()
    b4 = DeepfakeBenchB4(weights_dir / "effnb4_best.pth").to(device)
    b4.eval()
    arc = ArcFaceEmbedder(onnx_path=weights_dir / "w600k_r50.onnx")
    yunet = YuNetDetector(model_path=YUNET_ONNX_PATH, score_threshold=0.80)

    presets_out.mkdir(parents=True, exist_ok=True)
    gallery_out.mkdir(parents=True, exist_ok=True)

    ffpp_root = datasets_dir / "FaceForensics++"
    celeb_root = datasets_dir / "Celeb-DF-v2"

    # Populate 20-celebrity gallery from Celeb-DF-v2 Celeb-real
    test_lines = (celeb_root / "List_of_testing_videos.txt").read_text(encoding="utf-8").splitlines()
    celeb_real_by_id: dict[str, list[Path]] = defaultdict(list)
    for p in sorted((celeb_root / "Celeb-real").glob("*.mp4")):
        info = parse_celebdf_relpath(f"Celeb-real/{p.name}")
        celeb_real_by_id[info["base_actor"]].append(p)

    # Find Celeb-DF test fake clip for Case 4 where target idB has >=2 real interview videos
    case4_clip = None
    case4_ref_videos: list[Path] = []
    case4_target_id = None
    test_fakes = []
    for ln in test_lines:
        parts = ln.strip().split()
        if len(parts) == 2 and parts[0] == "0":
            rel = parts[1].replace("\\", "/")
            info = parse_celebdf_relpath(rel)
            tid = info["target_portrait_actor"]
            reals = [r for r in celeb_real_by_id.get(tid, []) if info["interview_id"] not in r.stem]
            if len(reals) >= 2 and (celeb_root / rel).is_file():
                test_fakes.append((celeb_root / rel, rel, tid, reals))
    if test_fakes:
        # Pick one with good resolution/length
        case4_clip, case4_rel, case4_target_id, case4_ref_videos = test_fakes[min(3, len(test_fakes) - 1)]

    # Build 20-celebrity gallery (prioritizing case4_target_id first)
    celeb_ids = sorted(k for k, v in celeb_real_by_id.items() if len(v) >= 2)
    if case4_target_id and case4_target_id in celeb_ids:
        celeb_ids.remove(case4_target_id)
        celeb_ids.insert(0, case4_target_id)
    for cid in celeb_ids[:20]:
        vids = celeb_real_by_id[cid]
        cdir = gallery_out / f"Celeb_{cid}"
        _save_face_ref_jpg(vids[0], cdir / "ref_1.jpg", yunet, 0.25)
        _save_face_ref_jpg(vids[min(1, len(vids) - 1)], cdir / "ref_2.jpg", yunet, 0.55)

    # Preset 1 & 3 source clips (already exist locally in data/FaceForensics++-sample, extract 30fps features + refs)
    meta: dict[str, Any] = {}

    # Case 1: Deepfakes 585_599 (target = 599)
    p1_vid = ffpp_root / "manipulated_sequences/Deepfakes/c23/videos/585_599.mp4"
    p1_ref_vid = ffpp_root / "original_sequences/youtube/c23/videos/599.mp4"
    if p1_vid.is_file():
        _extract_full_30fps_clip(p1_vid, presets_out / "case_1" / "features_30fps.npz", gend, b4, arc, yunet, device)
        _save_face_ref_jpg(p1_ref_vid, presets_out / "case_1" / "ref_1.jpg", yunet, 0.20)
        _save_face_ref_jpg(p1_ref_vid, presets_out / "case_1" / "ref_2.jpg", yunet, 0.70)
        meta["case_1"] = {"title": "演播室多人消路人误报 (585_599)", "target": "599", "local_video_rel": "data/FaceForensics++-sample/manipulated_sequences/Deepfakes/c23/videos/585_599.mp4"}

    # Case 2: 20s local spliced clip
    c2 = spliced_manifest.get("preset_case2")
    if c2 and Path(c2["video_path"]).is_file():
        c2_dst = presets_out / "case_2" / "source.mp4"
        c2_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(c2["video_path"], c2_dst)
        _extract_full_30fps_clip(c2_dst, presets_out / "case_2" / "features_30fps.npz", gend, b4, arc, yunet, device)
        ref_id = c2["target_portrait_actor"]
        ref_vid = ffpp_root / f"original_sequences/youtube/c23/videos/{ref_id}.mp4"
        _save_face_ref_jpg(ref_vid, presets_out / "case_2" / "ref_1.jpg", yunet, 0.25)
        _save_face_ref_jpg(ref_vid, presets_out / "case_2" / "ref_2.jpg", yunet, 0.75)
        meta["case_2"] = {
            "title": "20秒真视频局部换脸混剪定位",
            "target": ref_id,
            "gt_t_start": c2["t_start"],
            "gt_t_end": c2["t_end"],
            "method": c2["method"],
            "local_video_rel": "outputs/presets/case_2/source.mp4",
        }

    # Case 3: FaceShifter 599_585 (target = 585)
    p3_vid = ffpp_root / "manipulated_sequences/FaceShifter/c23/videos/599_585.mp4"
    p3_ref_vid = ffpp_root / "original_sequences/youtube/c23/videos/585.mp4"
    if p3_vid.is_file():
        _extract_full_30fps_clip(p3_vid, presets_out / "case_3" / "features_30fps.npz", gend, b4, arc, yunet, device)
        _save_face_ref_jpg(p3_ref_vid, presets_out / "case_3" / "ref_1.jpg", yunet, 0.20)
        _save_face_ref_jpg(p3_ref_vid, presets_out / "case_3" / "ref_2.jpg", yunet, 0.70)
        meta["case_3"] = {"title": "未见算法 FaceShifter (599_585) 新旧对比", "target": "585", "local_video_rel": "data/FaceForensics++-sample/manipulated_sequences/FaceShifter/c23/videos/599_585.mp4"}

    # Case 4: Celeb-DF-v2 cross-interview star verification
    if case4_clip is not None:
        c4_dst = presets_out / "case_4" / "source.mp4"
        c4_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(case4_clip, c4_dst)
        _extract_full_30fps_clip(c4_dst, presets_out / "case_4" / "features_30fps.npz", gend, b4, arc, yunet, device)
        _save_face_ref_jpg(case4_ref_videos[0], presets_out / "case_4" / "ref_1.jpg", yunet, 0.30)
        _save_face_ref_jpg(case4_ref_videos[1], presets_out / "case_4" / "ref_2.jpg", yunet, 0.50)
        meta["case_4"] = {
            "title": f"Celeb-DF-v2 明星跨访谈肖像维权 ({case4_clip.stem})",
            "target": f"Celeb_{case4_target_id}",
            "celebdf_rel": case4_rel,
            "local_video_rel": "outputs/presets/case_4/source.mp4",
        }

    # Also extract 30fps features for original 585 & 599 for Phase 4 regression checks
    for oid in ("585", "599", "469", "481"):
        ov = ffpp_root / f"original_sequences/youtube/c23/videos/{oid}.mp4"
        if ov.is_file():
            _extract_full_30fps_clip(ov, presets_out / "sample_originals" / f"original_{oid}_30fps.npz", gend, b4, arc, yunet, device)

    (presets_out / "presets_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def pack_transfer_chunks(bundle_items: list[tuple[Path, str]], transfer_dir: Path, chunk_mb: int = 20) -> dict[str, Any]:
    """Archive lightweight cloud artifacts and split into <=20MB chunks with SHA-256 manifest."""
    transfer_dir.mkdir(parents=True, exist_ok=True)
    staging = transfer_dir / "staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    for src, arc_rel in bundle_items:
        if not src.exists():
            continue
        dst = staging / arc_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)

    tar_path = transfer_dir / "faceguard_bundle.tar"
    subprocess.run(["tar", "-cf", str(tar_path), "-C", str(staging), "."], check=True)
    shutil.rmtree(staging)

    # Split into chunk_mb binary slices
    for old in transfer_dir.glob("bundle.part_*"):
        old.unlink()
    chunk_size = chunk_mb * 1024 * 1024
    parts = []
    full_sha = hashlib.sha256()
    with tar_path.open("rb") as f:
        idx = 0
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            full_sha.update(buf)
            pname = f"bundle.part_{idx:03d}"
            ppath = transfer_dir / pname
            ppath.write_bytes(buf)
            parts.append({
                "name": pname,
                "size": len(buf),
                "sha256": hashlib.sha256(buf).hexdigest(),
            })
            idx += 1

    tar_size = tar_path.stat().st_size
    tar_path.unlink()
    manifest = {
        "archive_name": "faceguard_bundle.tar",
        "total_bytes": tar_size,
        "archive_sha256": full_sha.hexdigest(),
        "num_parts": len(parts),
        "parts": parts,
    }
    (transfer_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[transfer] Packed {tar_size / 1e6:.1f} MB into {len(parts)} chunks in {transfer_dir}", flush=True)
    return manifest
