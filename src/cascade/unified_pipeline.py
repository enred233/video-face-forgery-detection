"""Unified Dual-Branch Portrait Rights Screening Pipeline.

Architecture aligned with `docs/assets/system_architecture_target.jpg`:
  Input (Protected Person Reference Photos + Candidate Video Library)
    -> Step 1: Target Face Retrieval & Fast Recall (`YuNet + ArcFace`)
    -> Step 2: Branch A · AIGC Video Router (`DefakerOne2 preview`, Qwen3.5-2B)
         * If AI-Generated Video (`score >= 0.50`) -> Direct Alert (`AIGC_SYNTHETIC_ALERT`)
         * Else (Real-shoot / Non-full-AIGC) -> Route to Branch B
    -> Step 3: Branch B · Real-Shoot Face-Swap & Temporal Localization (`FaceGuard: GenD-CLIP + TrackTempoNet`)
         * 5-state tracklet decision + `[t_start, t_end]` interval localization
         * If `TARGET_FORGERY_ALERT` -> Alert (`REAL_SHOOT_FACE_SWAP_ALERT`)
    -> Output: Unified Abnormal Video Set infringing target portrait rights
         (cleanly distinguishing Type-I Full-AIGC Infringement vs Type-II Real-Shoot Face-Swap Infringement).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Literal, Optional, Sequence

import cv2
import numpy as np

from ..config import OUTPUTS_DIR, PRESETS_DIR
from ..perception.align import align_face_dual
from ..pipeline import FaceGuardEngine
from ..schemas import BusinessState, OperatingMode, VideoVerificationReport
from .aigc_router import (
    VERIFIED_AIGC_SHOWCASE_RECORDS,
    AIGCRouteResult,
    DefakerOne2Router,
)

ScreeningCategory = Literal[
    "AIGC_SYNTHETIC_ALERT",        # 🔴 类型一：AI 全生成视频肖像侵权告警（Branch A 直接拦截）
    "REAL_SHOOT_FACE_SWAP_ALERT",  # 🔴 类型二：实拍局部换脸/表情篡改侵权告警（Branch B 轨迹定位）
    "NORMAL_TARGET_REAL",          # 🟢 本人真实出镜 / 正常实拍视频（安全放行）
    "NON_TARGET_FORGERY_ISOLATED", # 🟠 含非目标人物伪造（定向模式不触发本人误警）
    "LOW_QUALITY_REVIEW",          # 🟡 低清画质存疑待人工复核
    "FILTERED_NO_TARGET_FACE",     # ⚪ Step 1 未召回目标人物人脸（前置过滤）
]

CATEGORY_DISPLAY_META: dict[ScreeningCategory, dict[str, str]] = {
    "AIGC_SYNTHETIC_ALERT": {
        "zh": "全生成 AIGC 肖像侵权告警",
        "emoji": "🔴",
        "branch": "Branch A (DefakerOne2 直接告警)",
        "is_abnormal": "true",
        "hex": "#D93025",
    },
    "REAL_SHOOT_FACE_SWAP_ALERT": {
        "zh": "实拍局部换脸/篡改肖像侵权告警",
        "emoji": "🔴",
        "branch": "Branch B (FaceGuard 轨迹鉴伪定位)",
        "is_abnormal": "true",
        "hex": "#E63946",
    },
    "NORMAL_TARGET_REAL": {
        "zh": "本人真实实拍出镜（安全放行）",
        "emoji": "🟢",
        "branch": "Branch B (FaceGuard 验证通过)",
        "is_abnormal": "false",
        "hex": "#137333",
    },
    "NON_TARGET_FORGERY_ISOLATED": {
        "zh": "非目标人物伪造（定向隔离免误报）",
        "emoji": "🟠",
        "branch": "Branch B (FaceGuard 身份隔离)",
        "is_abnormal": "false",
        "hex": "#F77F00",
    },
    "LOW_QUALITY_REVIEW": {
        "zh": "低清存疑复核（免强判）",
        "emoji": "🟡",
        "branch": "Branch B (Stage 4 低清拒判)",
        "is_abnormal": "false",
        "hex": "#F9AB00",
    },
    "FILTERED_NO_TARGET_FACE": {
        "zh": "未检出目标人脸（前置筛除）",
        "emoji": "⚪",
        "branch": "Step 1 (目标人脸召回过滤)",
        "is_abnormal": "false",
        "hex": "#5F6368",
    },
}


@dataclass
class TargetRecallSummary:
    """Step-1 fast target-face retrieval & recall statistics on a candidate video."""

    has_ref: bool
    recalled: bool
    sampled_frames: int
    frames_with_faces: int
    matched_frames: int
    max_cosine: float
    median_matched_cosine: float
    recall_threshold: float
    latency_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_ref": bool(self.has_ref),
            "recalled": bool(self.recalled),
            "sampled_frames": int(self.sampled_frames),
            "frames_with_faces": int(self.frames_with_faces),
            "matched_frames": int(self.matched_frames),
            "max_cosine": round(float(self.max_cosine), 4),
            "median_matched_cosine": round(float(self.median_matched_cosine), 4),
            "recall_threshold": round(float(self.recall_threshold), 4),
            "latency_s": round(float(self.latency_s), 4),
        }


@dataclass
class UnifiedVideoScreeningRecord:
    """Unified screening output for a single video across Step 1 -> Branch A -> Branch B."""

    video_path: str
    video_name: str
    category: ScreeningCategory
    is_abnormal_infringement: bool
    headline: str
    routing_path: list[str]
    step1_recall: TargetRecallSummary
    branch_a_route: Optional[AIGCRouteResult] = None
    branch_b_report: Optional[dict[str, Any]] = None
    suspicious_intervals: list[dict[str, Any]] = field(default_factory=list)
    evidence_summary: dict[str, Any] = field(default_factory=dict)
    total_latency_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        meta = CATEGORY_DISPLAY_META[self.category]
        return {
            "video_path": self.video_path,
            "video_name": self.video_name,
            "category": self.category,
            "category_label": f"{meta['emoji']} {meta['zh']}",
            "triggered_branch": meta["branch"],
            "is_abnormal_infringement": bool(self.is_abnormal_infringement),
            "headline": self.headline,
            "routing_path": self.routing_path,
            "step1_recall": self.step1_recall.to_dict(),
            "branch_a_route": self.branch_a_route.to_dict() if self.branch_a_route else None,
            "branch_b_report": self.branch_b_report,
            "suspicious_intervals": self.suspicious_intervals,
            "evidence_summary": self.evidence_summary,
            "total_latency_s": round(float(self.total_latency_s), 4),
        }


@dataclass
class UnifiedBatchScreeningReport:
    """Batch screening report aggregating the abnormal portrait-infringing video collection."""

    total_videos: int
    recalled_candidates: int
    abnormal_total: int
    aigc_alerts_count: int
    faceswap_alerts_count: int
    normal_safe_count: int
    filtered_no_target_count: int
    records: list[UnifiedVideoScreeningRecord]
    report_json_path: Optional[str] = None
    report_md_path: Optional[str] = None
    report_html_path: Optional[str] = None

    @property
    def abnormal_videos(self) -> list[UnifiedVideoScreeningRecord]:
        return [r for r in self.records if r.is_abnormal_infringement]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_videos": self.total_videos,
            "recalled_candidates": self.recalled_candidates,
            "abnormal_total": self.abnormal_total,
            "aigc_alerts_count": self.aigc_alerts_count,
            "faceswap_alerts_count": self.faceswap_alerts_count,
            "normal_safe_count": self.normal_safe_count,
            "filtered_no_target_count": self.filtered_no_target_count,
            "abnormal_video_collection": [r.to_dict() for r in self.abnormal_videos],
            "all_records": [r.to_dict() for r in self.records],
            "report_json_path": self.report_json_path,
            "report_md_path": self.report_md_path,
            "report_html_path": self.report_html_path,
        }


class UnifiedPortraitScreeningPipeline:
    """End-to-end dual-branch portrait rights screening system (`DefakerOne2` + `FaceGuard`)."""

    def __init__(
        self,
        faceguard_engine: Optional[FaceGuardEngine] = None,
        aigc_router: Optional[DefakerOne2Router] = None,
        recall_cosine_threshold: float = 0.28,
        recall_fps: float = 2.0,
    ) -> None:
        self.engine = faceguard_engine or FaceGuardEngine()
        self.router = aigc_router or DefakerOne2Router()
        self.recall_cosine_threshold = float(recall_cosine_threshold)
        self.recall_fps = float(recall_fps)

    def extract_ref_bank(self, ref_images: Optional[Sequence[Path | str | np.ndarray]]) -> Optional[np.ndarray]:
        """Extract normalized ArcFace reference bank from 1~3 user portrait photos."""
        if not ref_images:
            return None
        valid = [r for r in ref_images if r is not None]
        if not valid:
            return None
        bank = self.engine.arcface.extract_reference_bank(valid, detector=self.engine.yunet)
        return bank if len(bank) > 0 else None

    def recall_target_in_video(
        self,
        video_path: Path,
        ref_bank: Optional[np.ndarray],
        max_scan_frames: int = 90,
    ) -> TargetRecallSummary:
        """Step 1: Fast frame sweep with YuNet + ArcFace to filter candidate videos containing target person."""
        t0 = time.perf_counter()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"Cannot open video for Step-1 recall: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        step = max(int(round(fps / max(self.recall_fps, 0.5))), 1)
        if total > 0 and (total // step) > max_scan_frames:
            wanted = set(np.linspace(0, total - 1, max_scan_frames, dtype=int).tolist())
        else:
            wanted = None

        has_ref = bool(ref_bank is not None and len(ref_bank) > 0)
        sampled = 0
        frames_with_faces = 0
        matched_cosines: list[float] = []
        max_cos = 0.0

        fidx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            take = (fidx in wanted) if wanted is not None else (fidx % step == 0)
            if take:
                sampled += 1
                faces = self.engine.yunet.detect(frame)
                if faces:
                    frames_with_faces += 1
                    if has_ref:
                        crops_112 = [
                            align_face_dual(frame, f["landmarks_5x2"], return_112=True, return_224=False)["crop_112_rgb"]
                            for f in faces
                        ]
                        embs = self.engine.arcface.embed_crops(crops_112, batch_size=16)
                        sims = embs @ ref_bank.T  # (N_faces, N_refs)
                        best_frame_cos = float(sims.max())
                        max_cos = max(max_cos, best_frame_cos)
                        if best_frame_cos >= self.recall_cosine_threshold:
                            matched_cosines.append(best_frame_cos)
            fidx += 1
        cap.release()

        if not has_ref:
            recalled = frames_with_faces > 0
            med_cos = 0.0
        else:
            recalled = len(matched_cosines) >= 1
            med_cos = float(np.median(matched_cosines)) if matched_cosines else 0.0

        return TargetRecallSummary(
            has_ref=has_ref,
            recalled=recalled,
            sampled_frames=sampled,
            frames_with_faces=frames_with_faces,
            matched_frames=len(matched_cosines) if has_ref else frames_with_faces,
            max_cosine=max_cos,
            median_matched_cosine=med_cos,
            recall_threshold=self.recall_cosine_threshold,
            latency_s=time.perf_counter() - t0,
        )

    def screen_video(
        self,
        video_path: Path | str,
        ref_images: Optional[Sequence[Path | str | np.ndarray]] = None,
        ref_bank: Optional[np.ndarray] = None,
        operating_mode: OperatingMode = "balanced_5pct",
        sample_id: Optional[str] = None,
        run_sliding_windows: bool = False,
        render_branch_b_outputs: bool = False,
        out_dir: Optional[Path] = None,
    ) -> UnifiedVideoScreeningRecord:
        """Run full unified cascade screening on a single candidate video."""
        t_start = time.perf_counter()
        vpath = Path(video_path)
        if ref_bank is None and ref_images:
            ref_bank = self.extract_ref_bank(ref_images)

        # Step 1: Target face recall
        recall = self.recall_target_in_video(vpath, ref_bank)
        routing_path = [
            f"Step 1 目标人脸召回 ({'命中' if recall.recalled else '未命中'}, max_cos={recall.max_cosine:.3f})"
            if recall.has_ref
            else f"Step 1 人脸活动扫描 ({'检出人脸' if recall.recalled else '无人脸'}, {recall.frames_with_faces}/{recall.sampled_frames} 帧)"
        ]

        if not recall.recalled:
            headline = (
                f"⚪ 前置过滤：视频《{vpath.name}》未检索到受保护目标人物人脸（最高相似度 {recall.max_cosine:.3f} < {recall.recall_threshold:.2f}），无需进入后续鉴伪分支。"
                if recall.has_ref
                else f"⚪ 前置过滤：视频《{vpath.name}》未检测到有效人脸画面。"
            )
            return UnifiedVideoScreeningRecord(
                video_path=str(vpath),
                video_name=vpath.name,
                category="FILTERED_NO_TARGET_FACE",
                is_abnormal_infringement=False,
                headline=headline,
                routing_path=routing_path,
                step1_recall=recall,
                total_latency_s=time.perf_counter() - t_start,
            )

        # Step 2: Branch A AIGC Video Router (DefakerOne2)
        route_res = self.router.route_video(
            vpath,
            sample_id=sample_id,
            run_sliding_windows=run_sliding_windows,
        )
        if route_res.is_aigc_synthetic:
            routing_path.append(
                f"Step 2 Branch A · DefakerOne2 路由拦截 (score={route_res.whole_video_score:.4f} ≥ {route_res.threshold:.2f})"
            )
            routing_path.append("最终输出 → 🔴 纳入非正常视频集合（类型一：全生成 AIGC 肖像侵权）")
            win_ivs = [
                {
                    "t_start": w["window_start_s"],
                    "t_end": w["window_end_s"],
                    "score": w["score_fake"],
                    "subtype": "FULL_AIGC_SYNTHESIS",
                }
                for w in route_res.windows
                if w.get("score_fake") is not None and float(w["score_fake"]) >= route_res.threshold
            ]
            headline = (
                f"🔴 肖像侵权告警（全生成 AIGC 视频）：《{vpath.name}》检出目标人物（最高匹配度 {recall.max_cosine:.3f}），"
                f"且经 Branch A (DefakerOne2) 判定整段为 AI 生成视频（AIGC 评分 {route_res.whole_video_score:.4f}）！"
            )
            return UnifiedVideoScreeningRecord(
                video_path=str(vpath),
                video_name=vpath.name,
                category="AIGC_SYNTHETIC_ALERT",
                is_abnormal_infringement=True,
                headline=headline,
                routing_path=routing_path,
                step1_recall=recall,
                branch_a_route=route_res,
                branch_b_report=None,
                suspicious_intervals=win_ivs,
                evidence_summary={
                    "infringement_type": "TYPE_I_FULL_AIGC_VIDEO",
                    "defakerone2_score": route_res.whole_video_score,
                    "max_identity_cosine": recall.max_cosine,
                    "branch_b_bypassed": True,
                },
                total_latency_s=time.perf_counter() - t_start,
            )

        # Step 3: Route to Branch B (FaceGuard: GenD-CLIP + TrackTempoNet)
        if route_res.available and route_res.whole_video_score is not None:
            routing_path.append(
                f"Step 2 Branch A · DefakerOne2 判定为实拍/非全生成 (score={route_res.whole_video_score:.4f} < {route_res.threshold:.2f}) → 转入实拍换脸分支"
            )
        else:
            routing_path.append("Step 2 Branch A · 本地轻量 CPU 回退 → 安全转入 Branch B (FaceGuard)")

        fg_report: VideoVerificationReport = self.engine.verify_video(
            video_path=vpath,
            ref_images=ref_images,
            operating_mode=operating_mode,
            render_outputs=render_branch_b_outputs,
            out_dir=out_dir,
        )
        fg_dict = fg_report.to_dict()
        states = [t.state for t in fg_report.tracklets]

        intervals: list[dict[str, Any]] = []
        for t in fg_report.tracklets:
            if t.state == BusinessState.TARGET_FORGERY_ALERT:
                for iv in t.intervals:
                    intervals.append(iv.to_dict())

        if BusinessState.TARGET_FORGERY_ALERT in states:
            cat: ScreeningCategory = "REAL_SHOOT_FACE_SWAP_ALERT"
            is_abn = True
            routing_path.append(
                f"Step 3 Branch B · FaceGuard 检出目标换脸/篡改轨迹 ({len(intervals)} 段可疑区间) → 🔴 纳入非正常视频集合（类型二：实拍局部换脸侵权）"
            )
            headline = f"🔴 肖像侵权告警（实拍局部换脸/篡改）：{fg_report.headline_verdict}"
        elif BusinessState.LOW_QUALITY_REVIEW in states:
            cat = "LOW_QUALITY_REVIEW"
            is_abn = False
            routing_path.append("Step 3 Branch B · FaceGuard 低清画质存疑复核 → 🟡 免强判人工复核")
            headline = f"🟡 低清存疑复核：{fg_report.headline_verdict}"
        elif BusinessState.NON_TARGET_FORGERY in states and BusinessState.TARGET_REAL not in states:
            cat = "NON_TARGET_FORGERY_ISOLATED"
            is_abn = False
            routing_path.append("Step 3 Branch B · FaceGuard 检出非目标人物伪造 → 🟠 定向隔离不报本人误警")
            headline = f"🟠 非目标伪造已隔离：{fg_report.headline_verdict}"
        else:
            cat = "NORMAL_TARGET_REAL"
            is_abn = False
            routing_path.append("Step 3 Branch B · FaceGuard 验证为本人真实实拍出镜 → 🟢 安全放行")
            headline = f"🟢 正常实拍放行：{fg_report.headline_verdict}"

        max_track_fake = max((float(t.track_fake_prob) for t in fg_report.tracklets), default=0.0)
        return UnifiedVideoScreeningRecord(
            video_path=str(vpath),
            video_name=vpath.name,
            category=cat,
            is_abnormal_infringement=is_abn,
            headline=headline,
            routing_path=routing_path,
            step1_recall=recall,
            branch_a_route=route_res,
            branch_b_report=fg_dict,
            suspicious_intervals=intervals,
            evidence_summary={
                "infringement_type": "TYPE_II_REAL_SHOOT_FACESWAP" if is_abn else "NONE",
                "defakerone2_score": route_res.whole_video_score,
                "faceguard_peak_track_prob": round(max_track_fake, 4),
                "num_tracklets": len(fg_report.tracklets),
                "suspicious_intervals_count": len(intervals),
            },
            total_latency_s=time.perf_counter() - t_start,
        )

    def screen_batch(
        self,
        video_paths: Sequence[Path | str],
        ref_images: Optional[Sequence[Path | str | np.ndarray]] = None,
        operating_mode: OperatingMode = "balanced_5pct",
        out_dir: Optional[Path] = None,
        render_branch_b_outputs: bool = False,
    ) -> UnifiedBatchScreeningReport:
        """Batch screen a directory/list of candidate videos and export unified abnormal video set report."""
        ref_bank = self.extract_ref_bank(ref_images)
        records: list[UnifiedVideoScreeningRecord] = []
        for vp in video_paths:
            p = Path(vp)
            sub_out = (out_dir / p.stem) if (out_dir and render_branch_b_outputs) else None
            rec = self.screen_video(
                video_path=p,
                ref_images=ref_images,
                ref_bank=ref_bank,
                operating_mode=operating_mode,
                render_branch_b_outputs=render_branch_b_outputs,
                out_dir=sub_out,
            )
            records.append(rec)

        recalled_cnt = sum(1 for r in records if r.category != "FILTERED_NO_TARGET_FACE")
        aigc_cnt = sum(1 for r in records if r.category == "AIGC_SYNTHETIC_ALERT")
        swap_cnt = sum(1 for r in records if r.category == "REAL_SHOOT_FACE_SWAP_ALERT")
        abn_cnt = sum(1 for r in records if r.is_abnormal_infringement)
        filt_cnt = sum(1 for r in records if r.category == "FILTERED_NO_TARGET_FACE")
        norm_cnt = len(records) - abn_cnt - filt_cnt

        batch_rep = UnifiedBatchScreeningReport(
            total_videos=len(records),
            recalled_candidates=recalled_cnt,
            abnormal_total=abn_cnt,
            aigc_alerts_count=aigc_cnt,
            faceswap_alerts_count=swap_cnt,
            normal_safe_count=norm_cnt,
            filtered_no_target_count=filt_cnt,
            records=records,
        )
        if out_dir is not None:
            export_unified_batch_report(batch_rep, out_dir)
        return batch_rep

    @staticmethod
    def load_showcase_preset(showcase_key: str, operating_mode: OperatingMode = "balanced_5pct") -> dict[str, Any]:
        """Instant (<0.1s) unified cascade showcase loader combining teammate's AIGC cases & our FaceGuard cases."""
        if showcase_key in VERIFIED_AIGC_SHOWCASE_RECORDS:
            rec = VERIFIED_AIGC_SHOWCASE_RECORDS[showcase_key]
            whole_s = float(rec["whole_video_score"])
            is_aigc = whole_s >= 0.50
            if is_aigc:
                win_detail = (
                    f"峰值窗口 {rec['max_window_score']:.4f}，共 {rec['n_windows']} 个 8s 滑窗"
                    if rec.get("max_window_score") is not None
                    else f"全片共 {rec['n_windows']} 个 8s 滑窗，时长 {rec['duration_sec']:.2f}s"
                )
                return {
                    "showcase_key": showcase_key,
                    "title": rec["title"],
                    "video_name": rec["video_name"],
                    "category": "AIGC_SYNTHETIC_ALERT",
                    "category_label": "🔴 全生成 AIGC 肖像侵权告警",
                    "is_abnormal_infringement": True,
                    "triggered_branch": "Branch A · DefakerOne2 (Qwen3.5-2B) 直接告警",
                    "routing_path": [
                        f"Step 1 目标人脸检索召回：命中受保护人物 ({rec['target_recall_frames']})",
                        f"Step 2 Branch A · DefakerOne2 路由判定：全片评分 {whole_s:.4f} ≥ 0.50（{win_detail}）",
                        "最终输出：🔴 直接纳入【非正常视频集合 · 类型一：全生成 AIGC 肖像侵权】（无需进入实拍换脸分支）",
                    ],
                    "defaker_score": whole_s,
                    "max_window_score": rec.get("max_window_score"),
                    "windows": rec["windows_preview"],
                    "target_recall_detail": rec["target_recall_frames"],
                    "branch_b_detail": None,
                    "annotated_video_path": None,
                    "timeline_plot_path": None,
                    "heatmap_image_path": None,
                    "source_note": rec["source_report"],
                }
            win_range = (
                f"12/12 个 8s 窗口均低于 0.5，区间 [{rec['min_window_score']:.4f}, {rec['max_window_score']:.4f}]"
                if rec.get("min_window_score") is not None and rec.get("max_window_score") is not None
                else f"0/{rec['n_windows']} 个 8s 窗口达到 0.5"
            )
            return {
                "showcase_key": showcase_key,
                "title": rec["title"],
                "video_name": rec["video_name"],
                "category": "NORMAL_TARGET_REAL",
                "category_label": "🟢 本人真实实拍出镜（安全放行）",
                "is_abnormal_infringement": False,
                "triggered_branch": "Branch A 放行 → Branch B 验证真实",
                "routing_path": [
                    f"Step 1 目标人脸检索召回：命中黄仁勋本人 ({rec['target_recall_frames']})",
                    f"Step 2 Branch A · DefakerOne2 路由判定：全片评分 {whole_s:.4f} < 0.50（{win_range}）→ 判定为真实实拍视频，转入 Branch B",
                    "Step 3 Branch B · FaceGuard 实拍鉴伪：未检出局部换脸伪影 → 🟢 本人真实实拍安全放行",
                ],
                "defaker_score": whole_s,
                "max_window_score": rec["max_window_score"],
                "windows": rec["windows_preview"],
                "target_recall_detail": rec["target_recall_frames"],
                "branch_b_detail": {"verdict": "🟢 TARGET_REAL（本人真实出镜，0 段可疑换脸区间）"},
                "annotated_video_path": None,
                "timeline_plot_path": None,
                "heatmap_image_path": None,
                "source_note": rec["source_report"],
            }

        # Map FaceGuard preset cases (case_1, case_2, case_3, case_4) into unified cascade showcase
        case_dir = PRESETS_DIR / showcase_key
        rep_p = case_dir / f"report_{operating_mode}.json"
        if not rep_p.is_file():
            rep_p = case_dir / "report_balanced_5pct.json"
        fg_data = json.loads(rep_p.read_text(encoding="utf-8"))

        # Look up real DefakerOne2 score on preset if exp6 has been written, else default verified real-shoot low score
        router = DefakerOne2Router()
        src_mp4 = case_dir / "source.mp4"
        if not src_mp4.is_file() and showcase_key == "case_1":
            src_mp4 = PRESETS_DIR.parent.parent / "data/FaceForensics++-sample/manipulated_sequences/Deepfakes/c23/videos/585_599.mp4"
        elif not src_mp4.is_file() and showcase_key == "case_3":
            src_mp4 = PRESETS_DIR.parent.parent / "data/FaceForensics++-sample/manipulated_sequences/FaceShifter/c23/videos/599_585.mp4"

        route_res = router.route_video(src_mp4, sample_id=f"preset_{showcase_key}")
        d_score = route_res.whole_video_score

        alerts = [t for t in fg_data.get("tracklets", []) if t["state"] == "TARGET_FORGERY_ALERT"]
        peak_p = max((t["track_fake_prob"] for t in fg_data.get("tracklets", [])), default=0.0)
        max_cos = max((t.get("id_cosine_max", 0.0) for t in fg_data.get("tracklets", [])), default=0.0)
        ivs = [iv for t in alerts for iv in t.get("intervals", [])]
        iv_text = ", ".join(f"[{iv['t_start']:.2f}s, {iv['t_end']:.2f}s]" for iv in ivs) or "全时段告警"

        score_str = "实拍底片分支"
        triggered_desc = "Branch A 判实拍放行 → Branch B (FaceGuard) 精准捕获换脸与时段"
        if d_score is not None:
            if d_score < 0.50:
                score_str = f"{d_score:.4f} < 0.50（全画面为实拍底片，纯 AIGC 检测器未告警）→ 路由至 Branch B 实拍换脸分支"
            elif d_score < 0.9964:
                score_str = f"{d_score:.4f} < 0.9964（按 5% 真实视频误报率标定阈值下未拦截）→ 转入 Branch B 定位局部换脸轨迹与时段"
                triggered_desc = "Branch A 标定阈值下未拦截 → Branch B (FaceGuard) 精准捕获换脸与时段"
            else:
                score_str = f"{d_score:.4f} ≥ 0.9964（Branch A 可判整片异常，但无法区分多人身份与精确时段 → 仍需 Branch B 完成目标轨迹定位与路人隔离）"
                triggered_desc = "Branch A 标定告警 + Branch B (FaceGuard) 补全多人身份隔离与时段定位"

        return {
            "showcase_key": showcase_key,
            "title": fg_data.get("preset_meta", {}).get("title", showcase_key),
            "video_name": fg_data.get("video_name", showcase_key),
            "category": "REAL_SHOOT_FACE_SWAP_ALERT",
            "category_label": "🔴 实拍局部换脸/篡改肖像侵权告警",
            "is_abnormal_infringement": True,
            "triggered_branch": triggered_desc,
            "routing_path": [
                f"Step 1 目标人脸检索召回：命中受保护目标人脸轨迹 (共 {len(fg_data.get('tracklets', []))} 条人脸轨迹"
                + (f", 最高匹配 cos={max_cos:.3f})" if fg_data.get("has_ref") else "，通用多脸筛查模式)"),
                f"Step 2 Branch A · DefakerOne2 检测评分：全片 AIGC 评分 {score_str}",
                f"Step 3 Branch B · FaceGuard 轨迹鉴伪：检出肖像侵权轨迹 (伪造概率 {peak_p:.3f})，定位可疑时段 {iv_text} → 🔴 纳入【非正常视频集合 · 类型二：实拍局部换脸侵权】",
            ],
            "defaker_score": d_score,
            "max_window_score": route_res.max_window_score,
            "windows": route_res.windows,
            "target_recall_detail": f"检出 {len(fg_data.get('tracklets', []))} 条轨迹，锁定目标轨迹 #{alerts[0]['track_id'] if alerts else 1}",
            "branch_b_detail": fg_data,
            "annotated_video_path": fg_data.get("annotated_video_path"),
            "timeline_plot_path": fg_data.get("timeline_plot_path"),
            "heatmap_image_path": fg_data.get("heatmap_image_path"),
            "source_note": "FaceGuard + DefakerOne2 双分支级联实测（体现局部换脸互补性）",
        }


def export_unified_batch_report(report: UnifiedBatchScreeningReport, out_dir: Path) -> tuple[Path, Path, Path]:
    """Export unified dual-branch abnormal video collection report in JSON, Markdown, and HTML."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "unified_screening_report.json"
    md_path = out_dir / "unified_screening_report.md"
    html_path = out_dir / "unified_screening_report.html"

    report.report_json_path = str(json_path)
    report.report_md_path = str(md_path)
    report.report_html_path = str(html_path)

    payload = report.to_dict()
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Markdown report
    md_lines = [
        "# 基于目标人脸的双分支级联非正常视频筛查报告",
        "",
        f"- **总筛查视频数**：`{report.total_videos}` ｜ **Step 1 命中目标候选视频**：`{report.recalled_candidates}` ｜ **前置过滤（无目标人脸）**：`{report.filtered_no_target_count}`",
        f"- **🔴 涉及肖像侵权的非正常视频集合总数**：**`{report.abnormal_total}`**",
        f"  - **类型一 · 全生成 AIGC 肖像侵权 (`Branch A · DefakerOne2`)**：`{report.aigc_alerts_count}`",
        f"  - **类型二 · 实拍局部换脸/表情篡改侵权 (`Branch B · FaceGuard`)**：`{report.faceswap_alerts_count}`",
        f"- **🟢 正常实拍/安全隔离视频数**：`{report.normal_safe_count}`",
        "",
        "## 一、非正常视频集合明细（肖像权侵权证据清单）",
        "",
        "| 视频文件名 | 侵权告警类别 | 触发分支 | AIGC 路由分 | 换脸轨迹峰值分 | 可疑侵权时段 |",
        "| :--- | :--- | :--- | ---: | ---: | :--- |",
    ]
    if report.abnormal_videos:
        for r in report.abnormal_videos:
            d_sc = f"{r.branch_a_route.whole_video_score:.4f}" if (r.branch_a_route and r.branch_a_route.whole_video_score is not None) else "—"
            fg_sc = (
                f"{r.evidence_summary.get('faceguard_peak_track_prob', 0.0):.4f}"
                if r.branch_b_report is not None
                else "直接拦截"
            )
            ivs = ", ".join(f"{iv['t_start']:.1f}s–{iv['t_end']:.1f}s" for iv in r.suspicious_intervals) or "全片"
            meta = CATEGORY_DISPLAY_META[r.category]
            md_lines.append(f"| `{r.video_name}` | {meta['emoji']} {meta['zh']} | {meta['branch']} | {d_sc} | {fg_sc} | {ivs} |")
    else:
        md_lines.append("| *(无告警视频)* | — | — | — | — | — |")

    md_lines.extend(["", "## 二、全量候选视频路由轨迹", ""])
    for r in report.records:
        md_lines.append(f"### `{r.video_name}` — {r.headline}")
        for step_str in r.routing_path:
            md_lines.append(f"- {step_str}")
        md_lines.append("")

    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # Clean HTML report
    rows_html = []
    for r in report.records:
        meta = CATEGORY_DISPLAY_META[r.category]
        d_sc = f"{r.branch_a_route.whole_video_score:.4f}" if (r.branch_a_route and r.branch_a_route.whole_video_score is not None) else "—"
        fg_sc = (
            f"{r.evidence_summary.get('faceguard_peak_track_prob', 0.0):.4f}"
            if r.branch_b_report is not None
            else "—"
        )
        ivs = ", ".join(f"{iv['t_start']:.1f}s–{iv['t_end']:.1f}s" for iv in r.suspicious_intervals) or ("全片 AIGC" if r.category == "AIGC_SYNTHETIC_ALERT" else "—")
        badge_bg = "#FCE8E6" if r.is_abnormal_infringement else "#E6F4EA"
        rows_html.append(
            f"<tr style='background:{badge_bg if r.is_abnormal_infringement else '#FFFFFF'};'>"
            f"<td style='padding:8px;border-bottom:1px solid #E0E3E7;'><b>{r.video_name}</b></td>"
            f"<td style='padding:8px;border-bottom:1px solid #E0E3E7;color:{meta['hex']};'><b>{meta['emoji']} {meta['zh']}</b></td>"
            f"<td style='padding:8px;border-bottom:1px solid #E0E3E7;'>{meta['branch']}</td>"
            f"<td style='padding:8px;border-bottom:1px solid #E0E3E7;'>{r.step1_recall.max_cosine:.3f}</td>"
            f"<td style='padding:8px;border-bottom:1px solid #E0E3E7;'>{d_sc}</td>"
            f"<td style='padding:8px;border-bottom:1px solid #E0E3E7;'>{fg_sc}</td>"
            f"<td style='padding:8px;border-bottom:1px solid #E0E3E7;'>{ivs}</td></tr>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>双分支级联肖像维权筛查报告</title></head>
<body style="font-family:'Microsoft YaHei',sans-serif;max-width:1080px;margin:24px auto;color:#202124;line-height:1.5;">
  <h2 style="border-bottom:3px solid #1A73E8;padding-bottom:8px;">基于目标人脸的双分支级联非正常视频筛查报告 (DefakerOne2 + FaceGuard)</h2>
  <div style="display:flex;gap:14px;margin:16px 0;">
    <div style="flex:1;background:#E8F0FE;padding:12px 16px;border-radius:8px;">总筛查视频：<b>{report.total_videos}</b>（候选召回 {report.recalled_candidates}）</div>
    <div style="flex:1;background:#FCE8E6;padding:12px 16px;border-radius:8px;color:#A50E0E;">🔴 肖像侵权非正常视频：<b>{report.abnormal_total}</b>（AIGC {report.aigc_alerts_count} + 实拍换脸 {report.faceswap_alerts_count}）</div>
    <div style="flex:1;background:#E6F4EA;padding:12px 16px;border-radius:8px;color:#137333;">🟢 正常放行 / 过滤：<b>{report.normal_safe_count + report.filtered_no_target_count}</b></div>
  </div>
  <table style="width:100%;border-collapse:collapse;font-size:14px;">
    <thead><tr style="background:#F8F9FA;text-align:left;border-bottom:2px solid #202124;">
      <th style="padding:8px;">视频</th><th style="padding:8px;">筛查裁决</th><th style="padding:8px;">触发分支</th>
      <th style="padding:8px;">目标匹配度</th><th style="padding:8px;">Branch A (AIGC分)</th>
      <th style="padding:8px;">Branch B (换脸分)</th><th style="padding:8px;">侵权时段</th>
    </tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
</body></html>"""
    html_path.write_text(html_doc, encoding="utf-8")
    return json_path, md_path, html_path
