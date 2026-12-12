"""End-to-end FaceGuard inference engine (local CPU ONNX + TrackTempoNet + 1:N attribution)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np
import onnxruntime as ort
import torch

from .calibration.calibrator import CalibrationParams, sigmoid_np
from .calibration.decision import classify_tracklet_decision, summarize_video_verdict
from .config import (
    ABSTAIN_MIN_SIDE_PX,
    CALIBRATION_PARAMS_PATH,
    CLIP_MEAN,
    CLIP_STD,
    DEFAULT_TARGET_INFER_FPS,
    GALLERY_DIR,
    OUTPUTS_DIR,
    YUNET_ONNX_PATH,
    get_arcface_onnx_path,
    get_gend_vitb16_delta_path,
    get_gend_vitb16_int8_onnx_path,
    get_gend_vitb16_onnx_path,
    get_track_tempo_ckpt_path,
)
from .models.explain import compute_forgery_heatmap, overlay_heatmap_on_face
from .models.gend_clip import GenDCLIP
from .models.track_tempo import TrackTempoNet
from .perception.align import align_face_dual
from .perception.arcface import ArcFaceEmbedder, compute_identity_signals, l2_normalize
from .perception.detector import YuNetDetector
from .perception.quality import compute_quality_6d
from .perception.tracker import FaceTracker
from .render import (
    export_verification_report,
    render_annotated_video,
    render_timeline_comparison_plot,
)
from .schemas import BusinessState, OperatingMode, TrackletDecision, TrackletFeatures, VideoVerificationReport


class GenDONNXRunner:
    """CPU/GPU ONNXRuntime runner for GenD-CLIP ViT-B/16."""

    def __init__(self, onnx_path: Path | str) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"GenD-CLIP ONNX not found: {self.onnx_path}")
        avail = ort.get_available_providers()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.mean = np.array(CLIP_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(CLIP_STD, dtype=np.float32).reshape(1, 3, 1, 1)

    def infer(self, crops_224_rgb: np.ndarray | list[np.ndarray], batch_size: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if isinstance(crops_224_rgb, list):
            if not crops_224_rgb:
                return np.zeros((0, 768), np.float32), np.zeros((0, 2), np.float32), np.zeros((0, 3), np.float32)
            arr = np.stack(crops_224_rgb, axis=0)
        else:
            arr = np.asarray(crops_224_rgb)
        if arr.size == 0:
            return np.zeros((0, 768), np.float32), np.zeros((0, 2), np.float32), np.zeros((0, 3), np.float32)
        if arr.ndim == 3:
            arr = arr[None, ...]

        x = arr.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        x = (x - self.mean) / self.std
        zs, lbs, lts = [], [], []
        for s in range(0, len(x), batch_size):
            batch = np.ascontiguousarray(x[s : s + batch_size])
            oz, ob, ot = self.session.run(None, {self.input_name: batch})
            zs.append(oz.astype(np.float32))
            lbs.append(ob.astype(np.float32))
            lts.append(ot.astype(np.float32))
        return np.concatenate(zs, axis=0), np.concatenate(lbs, axis=0), np.concatenate(lts, axis=0)


class FaceGuardEngine:
    """Lazy-loading local inference & attribution engine."""

    def __init__(
        self,
        yunet_path: Path = YUNET_ONNX_PATH,
        arcface_path: Optional[Path] = None,
        gend_onnx_path: Optional[Path] = None,
        gend_delta_path: Optional[Path] = None,
        tempo_ckpt_path: Optional[Path] = None,
        calib_path: Path = CALIBRATION_PARAMS_PATH,
        gallery_dir: Path = GALLERY_DIR,
        use_int8: bool = False,
    ) -> None:
        self.yunet_path = Path(yunet_path)
        self.arcface_path = Path(arcface_path) if arcface_path else get_arcface_onnx_path()
        default_gend_onnx = get_gend_vitb16_int8_onnx_path() if use_int8 else get_gend_vitb16_onnx_path()
        self.gend_onnx_path = Path(gend_onnx_path) if gend_onnx_path else default_gend_onnx
        self.gend_delta_path = Path(gend_delta_path) if gend_delta_path else get_gend_vitb16_delta_path()
        self.tempo_ckpt_path = Path(tempo_ckpt_path) if tempo_ckpt_path else get_track_tempo_ckpt_path("bigru_full")
        self.calib_path = Path(calib_path)
        self.gallery_dir = Path(gallery_dir)

        self._yunet: Optional[YuNetDetector] = None
        self._arcface: Optional[ArcFaceEmbedder] = None
        self._gend_onnx: Optional[GenDONNXRunner] = None
        self._gend_pt_explain: Optional[GenDCLIP] = None
        self._tempo: Optional[TrackTempoNet] = None
        self._calib: Optional[CalibrationParams] = None
        self._gallery_cache: dict[str, dict[str, Any]] = {}

    @property
    def yunet(self) -> YuNetDetector:
        if self._yunet is None:
            self._yunet = YuNetDetector(model_path=self.yunet_path, score_threshold=0.80, max_det_dim=960)
        return self._yunet

    @property
    def arcface(self) -> ArcFaceEmbedder:
        if self._arcface is None:
            self._arcface = ArcFaceEmbedder(onnx_path=self.arcface_path)
        return self._arcface

    @property
    def gend_onnx(self) -> GenDONNXRunner:
        if self._gend_onnx is None:
            self._gend_onnx = GenDONNXRunner(self.gend_onnx_path)
        return self._gend_onnx

    @property
    def tempo(self) -> TrackTempoNet:
        if self._tempo is None:
            self._tempo, _ = TrackTempoNet.load_checkpoint(self.tempo_ckpt_path, map_location="cpu")
            self._tempo.eval()
        return self._tempo

    @property
    def calib(self) -> CalibrationParams:
        if self._calib is None:
            self._calib = CalibrationParams.load(self.calib_path)
        return self._calib

    def get_explainer_model(self) -> Optional[GenDCLIP]:
        if self._gend_pt_explain is None and self.gend_delta_path.is_file():
            try:
                mdl = GenDCLIP(backbone_name="openai/clip-vit-base-patch16", mode="gend", local_files_only=True)
            except OSError:
                mdl = GenDCLIP(backbone_name="openai/clip-vit-base-patch16", mode="gend", local_files_only=False)
            mdl.load_delta_checkpoint(self.gend_delta_path, map_location="cpu")
            mdl.eval()
            self._gend_pt_explain = mdl
        return self._gend_pt_explain

    def extract_tracks_from_video(
        self,
        video_path: Path | str,
        target_fps: float = DEFAULT_TARGET_INFER_FPS,
        max_frames_sampled: int = 240,
    ) -> tuple[list[TrackletFeatures], dict[int, list[np.ndarray]], dict[str, Any]]:
        """Decode video at smart target_fps, detect, align, embed, track, and extract CLIP features."""
        vpath = Path(video_path)
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {vpath}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        step = max(int(round(fps / max(target_fps, 1.0))), 1)
        if declared > 0 and (declared // step) > max_frames_sampled:
            sample_set = set(np.linspace(0, declared - 1, max_frames_sampled, dtype=int).tolist())
        else:
            sample_set = None

        tracker = FaceTracker(fps=fps, max_age_sec=1.5)
        all_crops_224: list[np.ndarray] = []
        fidx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            do_sample = (fidx in sample_set) if sample_set is not None else (fidx % step == 0)
            if do_sample:
                faces = self.yunet.detect(frame)
                if faces:
                    crops_112, enriched = [], []
                    for f in faces:
                        al = align_face_dual(frame, f["landmarks_5x2"], return_112=True, return_224=True)
                        q6 = compute_quality_6d(
                            f["bbox_xywh"],
                            (fw, fh),
                            f["det_score"],
                            al["crop_112_rgb"],
                            f["landmarks_5x2"],
                            al["lstsq_residual"],
                        )
                        crops_112.append(al["crop_112_rgb"])
                        enriched.append({
                            **f,
                            "quality_6d": q6,
                            "crop_224_rgb": al["crop_224_rgb"],
                        })
                    embs = self.arcface.embed_crops(crops_112, batch_size=32)
                    tracker.step(fidx, fidx / max(fps, 1.0), enriched, embs)
            fidx += 1
        cap.release()

        raw_tracks = tracker.finalize(min_length=2)
        tracklets: list[TrackletFeatures] = []
        crops_by_tid: dict[int, list[np.ndarray]] = {}

        for trk in raw_tracks:
            z_cls, logits_bin, logits_type = self.gend_onnx.infer(trk.crops_224, batch_size=32)
            e_seq = np.stack(trk.embeddings, axis=0).astype(np.float32)
            id_sig = compute_identity_signals(e_seq, None)
            e_mean = l2_normalize(e_seq.mean(axis=0, keepdims=True), axis=-1)[0]

            tf = TrackletFeatures(
                track_id=trk.track_id,
                video_id=vpath.stem,
                fps=fps,
                total_video_frames=fidx,
                frame_indices=np.asarray(trk.frame_indices, dtype=np.int32),
                timestamps_sec=np.asarray(trk.timestamps, dtype=np.float32),
                bboxes_xywh=np.stack(trk.bboxes).astype(np.float32),
                min_sides_px=np.asarray(trk.min_sides, dtype=np.float32),
                q_t=np.stack(trk.q_t_list).astype(np.float32),
                z_cls=z_cls,
                logits_bin=logits_bin,
                logits_type=logits_type,
                id_jitter=id_sig[:, 3],
                e_t=e_seq,
                e_mean=e_mean,
                det_scores=np.asarray(trk.det_scores, dtype=np.float32),
            )
            tracklets.append(tf)
            crops_by_tid[trk.track_id] = trk.crops_224

        meta = {"fps": fps, "total_frames": fidx, "width": fw, "height": fh}
        return tracklets, crops_by_tid, meta

    @torch.inference_mode()
    def decide_on_tracklets(
        self,
        tracklets: list[TrackletFeatures],
        ref_bank: Optional[np.ndarray],
        operating_mode: OperatingMode = "balanced_5pct",
    ) -> list[TrackletDecision]:
        has_ref = bool(ref_bank is not None and len(ref_bank) > 0)
        decisions: list[TrackletDecision] = []
        for trk in tracklets:
            e_seq = trk.e_t if trk.e_t is not None else np.repeat(trk.e_mean[None, :], len(trk.z_cls), axis=0)
            id_feats = compute_identity_signals(e_seq, ref_bank if has_ref else None)
            out = self.tempo(
                torch.from_numpy(trk.z_cls[None, ...].astype(np.float32)),
                torch.from_numpy(trk.logits_bin[None, ...].astype(np.float32)),
                torch.from_numpy(trk.logits_type[None, ...].astype(np.float32)),
                torch.from_numpy(trk.q_t[None, ...].astype(np.float32)),
                torch.from_numpy(id_feats[None, ...].astype(np.float32)),
                force_ref_drop=not has_ref,
            )
            fl = out["frame_logits"][0].numpy()
            id_logit = float(out["id_match_logit"][0].item())
            t_logits = out["type_logits"][0].numpy()
            q_gate = out["quality_gate"][0].numpy()
            dec = classify_tracklet_decision(
                track=trk,
                frame_logits=fl,
                id_match_logit=id_logit,
                type_logits=t_logits,
                quality_gate=q_gate,
                id_cos_mean=float(id_feats[:, 0].mean()) if has_ref else 0.0,
                id_cos_max=float(id_feats[:, 1].max()) if has_ref else 0.0,
                has_ref=has_ref,
                calib=self.calib,
                operating_mode=operating_mode,
            )
            decisions.append(dec)
        return decisions

    def verify_video(
        self,
        video_path: Path | str,
        ref_images: Optional[Sequence[Path | str | np.ndarray]] = None,
        operating_mode: OperatingMode = "balanced_5pct",
        target_fps: float = DEFAULT_TARGET_INFER_FPS,
        render_outputs: bool = True,
        out_dir: Optional[Path] = None,
        baseline_b4_ts: Optional[np.ndarray] = None,
        baseline_b4_probs: Optional[np.ndarray] = None,
    ) -> VideoVerificationReport:
        """Run full verification pipeline on an arbitrary video with optional 1~3 reference photos."""
        vpath = Path(video_path)
        ref_bank = None
        if ref_images:
            valid_refs = [r for r in ref_images if r is not None]
            if valid_refs:
                bank = self.arcface.extract_reference_bank(valid_refs, detector=self.yunet)
                if len(bank) > 0:
                    ref_bank = bank

        tracklets, crops_by_tid, meta = self.extract_tracks_from_video(vpath, target_fps=target_fps)
        decisions = self.decide_on_tracklets(tracklets, ref_bank, operating_mode=operating_mode)
        report = summarize_video_verdict(
            video_path=str(vpath),
            video_name=vpath.name,
            fps=meta["fps"],
            total_frames=meta["total_frames"],
            has_ref=bool(ref_bank is not None),
            operating_mode=operating_mode,
            decisions=decisions,
        )

        if render_outputs:
            run_dir = out_dir or (OUTPUTS_DIR / "live_runs" / f"{vpath.stem}_{int(time.time())}")
            run_dir.mkdir(parents=True, exist_ok=True)
            ann_mp4 = render_annotated_video(vpath, decisions, run_dir / "annotated.mp4")
            tau_high, _ = self.calib.get_thresholds(operating_mode)
            tl_png = render_timeline_comparison_plot(
                decisions,
                run_dir / "timeline_comparison.png",
                tau_high=tau_high,
                baseline_b4_ts=baseline_b4_ts,
                baseline_b4_probs=baseline_b4_probs,
            )
            hm_png = self._render_peak_heatmap(decisions, crops_by_tid, run_dir / "peak_heatmap.png")
            report.annotated_video_path = str(ann_mp4)
            report.timeline_plot_path = str(tl_png)
            report.heatmap_image_path = str(hm_png) if hm_png else None
            md_p, html_p = export_verification_report(report, run_dir / "report.md", run_dir / "report.html")
            report.report_md_path = str(md_p)
            report.report_html_path = str(html_p)

        return report

    def _render_peak_heatmap(
        self,
        decisions: list[TrackletDecision],
        crops_by_tid: dict[int, list[np.ndarray]],
        out_png: Path,
    ) -> Optional[Path]:
        if not decisions:
            return None
        alerts = [d for d in decisions if d.state in (BusinessState.TARGET_FORGERY_ALERT, BusinessState.NON_TARGET_FORGERY)]
        target = max(alerts, key=lambda d: d.peak_prob) if alerts else max(decisions, key=lambda d: d.peak_prob)
        crops = crops_by_tid.get(target.track_id)
        if not crops:
            return None
        rel_idx = int(np.argmax(target.frame_probs)) if len(target.frame_probs) else 0
        peak_rgb = crops[min(rel_idx, len(crops) - 1)]

        explainer = self.get_explainer_model()
        if explainer is not None:
            hm = compute_forgery_heatmap(explainer, peak_rgb, device="cpu", target_class=1)
            overlay = overlay_heatmap_on_face(peak_rgb, hm, alpha=0.45)
        else:
            overlay = peak_rgb

        # Side-by-side original face crop & anomaly heatmap overlay (Unicode-safe write)
        pair_img = np.hstack([peak_rgb, overlay])
        out_png.parent.mkdir(parents=True, exist_ok=True)
        ok, enc = cv2.imencode(".png", cv2.cvtColor(pair_img, cv2.COLOR_RGB2BGR))
        if ok:
            out_png.write_bytes(enc.tobytes())
        return out_png

    def load_gallery(self, force_refresh: bool = False) -> dict[str, dict[str, Any]]:
        """Scan gallery/<person_name>/ and extract/cache ArcFace embeddings (hot-reloadable)."""
        if force_refresh:
            self._gallery_cache.clear()
        if not self.gallery_dir.is_dir():
            return {}

        img_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        active_names = set()
        for person_dir in sorted(self.gallery_dir.iterdir()):
            if not person_dir.is_dir():
                continue
            imgs = sorted(p for p in person_dir.iterdir() if p.suffix.lower() in img_exts)
            if not imgs:
                continue
            name = person_dir.name
            active_names.add(name)
            sig = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in imgs)
            cached = self._gallery_cache.get(name)
            if cached is not None and cached["sig"] == sig:
                continue
            bank = self.arcface.extract_reference_bank(imgs, detector=self.yunet)
            if len(bank) == 0:
                continue
            proto = l2_normalize(bank.mean(axis=0, keepdims=True), axis=-1)[0]
            self._gallery_cache[name] = {
                "name": name,
                "sig": sig,
                "bank": bank,
                "proto": proto,
                "thumb_path": str(imgs[0]),
                "num_refs": len(imgs),
            }

        for stale in list(self._gallery_cache.keys()):
            if stale not in active_names:
                del self._gallery_cache[stale]
        return self._gallery_cache

    @torch.inference_mode()
    def attribute_from_gallery(
        self,
        video_path: Path | str,
        operating_mode: OperatingMode = "balanced_5pct",
        target_fps: float = DEFAULT_TARGET_INFER_FPS,
        top_k: int = 3,
        out_dir: Optional[Path] = None,
    ) -> dict[str, Any]:
        """Tab 2: 1:N identity attribution for forged face tracks against gallery/."""
        gallery = self.load_gallery(force_refresh=False)
        vpath = Path(video_path)
        tracklets, _, meta = self.extract_tracks_from_video(vpath, target_fps=target_fps)
        # First run general no-ref forgery detection to locate manipulated tracks
        gen_decisions = self.decide_on_tracklets(tracklets, ref_bank=None, operating_mode=operating_mode)

        fake_tracks = [
            (trk, dec)
            for trk, dec in zip(tracklets, gen_decisions)
            if dec.state in (BusinessState.TARGET_FORGERY_ALERT, BusinessState.LOW_QUALITY_REVIEW)
        ]
        # If no track crossed alert threshold, fall back to highest-risk tracklet for inspection
        if not fake_tracks and tracklets:
            best_i = int(np.argmax([d.track_fake_prob for d in gen_decisions]))
            fake_tracks = [(tracklets[best_i], gen_decisions[best_i])]

        matches_by_track: list[dict[str, Any]] = []
        for trk, dec in fake_tracks:
            e_seq = trk.e_t if trk.e_t is not None else np.repeat(trk.e_mean[None, :], len(trk.z_cls), axis=0)
            scored = []
            for pname, pinfo in gallery.items():
                id_feats = compute_identity_signals(e_seq, pinfo["bank"])
                cos_mean = float(id_feats[:, 0].mean())
                cos_max = float(id_feats[:, 1].max())
                out = self.tempo(
                    torch.from_numpy(trk.z_cls[None, ...].astype(np.float32)),
                    torch.from_numpy(trk.logits_bin[None, ...].astype(np.float32)),
                    torch.from_numpy(trk.logits_type[None, ...].astype(np.float32)),
                    torch.from_numpy(trk.q_t[None, ...].astype(np.float32)),
                    torch.from_numpy(id_feats[None, ...].astype(np.float32)),
                    force_ref_drop=False,
                )
                id_prob = float(sigmoid_np(float(out["id_match_logit"][0].item()) / max(self.calib.temp_id, 1e-4)))
                scored.append({
                    "person_name": pname,
                    "cosine_mean": round(cos_mean, 4),
                    "cosine_max": round(cos_max, 4),
                    "id_match_prob": round(id_prob, 4),
                    "thumb_path": pinfo["thumb_path"],
                    "intervals": [iv.to_dict() for iv in dec.intervals],
                    "track_fake_prob": round(float(dec.track_fake_prob), 4),
                })
            scored.sort(key=lambda x: (x["cosine_max"], x["id_match_prob"]), reverse=True)
            matches_by_track.append({
                "track_id": trk.track_id,
                "track_fake_prob": round(float(dec.track_fake_prob), 4),
                "is_forgery": dec.state == BusinessState.TARGET_FORGERY_ALERT,
                "intervals": [iv.to_dict() for iv in dec.intervals],
                "top_matches": scored[:top_k],
            })

        run_dir = out_dir or (OUTPUTS_DIR / "live_runs" / f"attrib_{vpath.stem}_{int(time.time())}")
        ann_mp4 = render_annotated_video(vpath, gen_decisions, run_dir / "attributed.mp4")

        return {
            "video_name": vpath.name,
            "gallery_size": len(gallery),
            "annotated_video_path": str(ann_mp4),
            "track_attributions": matches_by_track,
        }
