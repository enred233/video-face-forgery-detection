"""Generate Preset Case 3 (FaceShifter 599_585 vs Baseline 0) locally from DATA_SAMPLE_DIR."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from efficientnet_pytorch import EfficientNet

from src.config import (
    B4_WEIGHTS_PATH,
    CLIP_MEAN,
    CLIP_STD,
    DATA_SAMPLE_DIR,
    PRESETS_DIR,
    YUNET_ONNX_PATH,
    get_arcface_onnx_path,
    get_gend_vitb16_delta_path,
)
from src.models.explain import compute_forgery_heatmap, overlay_heatmap_on_face
from src.models.gend_clip import GenDCLIP
from src.perception.align import align_face_dual
from src.perception.arcface import ArcFaceEmbedder
from src.perception.detector import YuNetDetector
from src.perception.quality import compute_quality_6d
from src.perception.tracker import FaceTracker


class DeepfakeBenchB4(nn.Module):
    def __init__(self, weights_path: Path) -> None:
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.efficientnet = EfficientNet.from_name("efficientnet-b4")
        self.backbone.efficientnet._conv_stem = nn.Conv2d(3, 48, 3, 2, bias=False)
        self.backbone.efficientnet._fc = nn.Identity()
        self.backbone.last_layer = nn.Linear(1792, 2)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.load_state_dict(state, strict=True)
        self.backbone.efficientnet.set_swish(memory_efficient=False)

    def forward(self, x_256: torch.Tensor) -> torch.Tensor:
        feat = self.backbone.efficientnet.extract_features(x_256)
        return self.backbone.last_layer(F.adaptive_avg_pool2d(feat, 1).flatten(1))


def _save_face_ref_jpg(video_path: Path, out_jpg: Path, yunet: YuNetDetector, frame_frac: float) -> bool:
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
            ok_enc, enc = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if ok_enc:
                out_jpg.write_bytes(enc.tobytes())
            cap.release()
            return ok_enc
    cap.release()
    return False


def main() -> None:
    vid = DATA_SAMPLE_DIR / "manipulated_sequences" / "FaceShifter" / "c23" / "videos" / "599_585.mp4"
    ref_vid = DATA_SAMPLE_DIR / "original_sequences" / "youtube" / "c23" / "videos" / "585.mp4"
    if not vid.is_file() or not ref_vid.is_file():
        raise FileNotFoundError(f"Missing Case 3 source videos: {vid} or {ref_vid}")

    case3_dir = PRESETS_DIR / "case_3"
    case3_dir.mkdir(parents=True, exist_ok=True)
    npz_path = case3_dir / "features_30fps.npz"

    yunet = YuNetDetector(model_path=YUNET_ONNX_PATH, score_threshold=0.80)
    gend = GenDCLIP(backbone_name="openai/clip-vit-base-patch16", mode="gend", local_files_only=True)
    gend.load_delta_checkpoint(get_gend_vitb16_delta_path(), map_location="cpu")
    gend.eval()

    if npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as d:
            fi_arr = d["frame_indices"].astype(np.int32)
            bb_arr = d["bboxes"].astype(np.float32)
            landmarks = None
            logits_bin = d["logits_bin"].astype(np.float32)
        probs = torch.softmax(torch.from_numpy(logits_bin), dim=-1)[:, 1].numpy()
        peak_i = int(np.argmax(probs))
        peak_frame_idx = int(fi_arr[peak_i])
        cap = cv2.VideoCapture(str(vid))
        cap.set(cv2.CAP_PROP_POS_FRAMES, peak_frame_idx)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise IOError(f"Failed reading peak frame {peak_frame_idx} from {vid}")
        faces = yunet.detect(frame)
        # Match bbox closest to bb_arr[peak_i]
        tx, ty, tw, th = bb_arr[peak_i]
        best_f = min(faces, key=lambda f: abs(f["bbox_xywh"][0] - tx) + abs(f["bbox_xywh"][1] - ty))
        al = align_face_dual(frame, best_f["landmarks_5x2"], return_112=False, return_224=True)
        peak_rgb = al["crop_224_rgb"]
    else:
        arc = ArcFaceEmbedder(onnx_path=get_arcface_onnx_path())
        b4 = DeepfakeBenchB4(B4_WEIGHTS_PATH)
        b4.eval()

        cap = cv2.VideoCapture(str(vid))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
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

        c112 = np.stack(crops112)
        c224 = np.stack(crops224)
        fi_arr = np.asarray(frames_idx, dtype=np.int32)
        bb_arr = np.stack(bboxes).astype(np.float32)
        q_arr = np.stack(q6s).astype(np.float32)

        embs = arc.embed_crops(c112, batch_size=64)

        mean = torch.tensor(CLIP_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(CLIP_STD).view(1, 3, 1, 1)
        zs, lbs, lts, b4ps = [], [], [], []
        with torch.no_grad():
            for s in range(0, len(c224), 32):
                x_raw = torch.from_numpy(c224[s : s + 32]).permute(0, 3, 1, 2).float()
                x_clip = (x_raw / 255.0 - mean) / std
                out = gend(x_clip)
                zs.append(out["z_cls"].half().numpy())
                lbs.append(out["logits_bin"].float().numpy())
                lts.append(out["logits_type"].float().numpy())

                x_b4 = F.interpolate(x_raw, size=(256, 256), mode="bilinear", align_corners=False) / 127.5 - 1.0
                b4ps.append(F.softmax(b4(x_b4), dim=-1)[:, 1].numpy())

        z_cls = np.concatenate(zs, axis=0)
        logits_bin = np.concatenate(lbs, axis=0)
        logits_type = np.concatenate(lts, axis=0)
        b4_probs = np.concatenate(b4ps, axis=0).astype(np.float32)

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

        np.savez(
            npz_path,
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
        probs = torch.softmax(torch.from_numpy(logits_bin), dim=-1)[:, 1].numpy()
        peak_i = int(np.argmax(probs))
        peak_rgb = c224[peak_i]

    with torch.enable_grad():
        hm = compute_forgery_heatmap(gend, peak_rgb, device="cpu", target_class=1)
        overlay = overlay_heatmap_on_face(peak_rgb, hm, alpha=0.45)

    ok1, b1 = cv2.imencode(".png", cv2.cvtColor(peak_rgb, cv2.COLOR_RGB2BGR))
    ok2, b2 = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    if ok1:
        (case3_dir / "peak_face_224.png").write_bytes(b1.tobytes())
    if ok2:
        (case3_dir / "heatmap_overlay.png").write_bytes(b2.tobytes())

    _save_face_ref_jpg(ref_vid, case3_dir / "ref_1.jpg", yunet, 0.20)
    _save_face_ref_jpg(ref_vid, case3_dir / "ref_2.jpg", yunet, 0.70)

    meta_p = PRESETS_DIR / "presets_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
    ordered_meta = {}
    for k in ("case_1", "case_2"):
        if k in meta:
            ordered_meta[k] = meta[k]
    ordered_meta["case_3"] = {
        "title": "未见算法 FaceShifter (599_585) 新旧对比",
        "target": "585",
        "local_video_rel": "data/FaceForensics++-sample/manipulated_sequences/FaceShifter/c23/videos/599_585.mp4",
    }
    if "case_4" in meta:
        ordered_meta["case_4"] = meta["case_4"]
    meta_p.write_text(json.dumps(ordered_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[case_3] Built 30fps features ({len(fi_arr)} detections) + refs + heatmap OK!")


if __name__ == "__main__":
    main()
