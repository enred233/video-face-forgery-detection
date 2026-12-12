"""Frozen data schemas and five-state business matrix contracts for FaceGuard."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Optional

import numpy as np


class BusinessState(str, Enum):
    """Five-state portrait verification & general forgery business matrix."""

    TARGET_REAL = "TARGET_REAL"  # 🟢 本人·真实出镜
    TARGET_FORGERY_ALERT = "TARGET_FORGERY_ALERT"  # 🔴 肖像侵权告警 / 通用伪造告警
    UNRELATED_REAL = "UNRELATED_REAL"  # ⚪ 无关人物（灰框静默）
    NON_TARGET_FORGERY = "NON_TARGET_FORGERY"  # 🟠 非目标人物伪造
    LOW_QUALITY_SKIP = "LOW_QUALITY_SKIP"  # ⚪ 低清免强判（低风险略过）
    LOW_QUALITY_REVIEW = "LOW_QUALITY_REVIEW"  # 🟡 低清存疑复核（高风险但低质）


STATE_DISPLAY_META: dict[BusinessState, dict[str, str]] = {
    BusinessState.TARGET_REAL: {
        "zh": "本人·真实出镜",
        "general_zh": "真实人脸",
        "emoji": "🟢",
        "hex": "#18B87A",
        "bgr": (122, 184, 24),
    },
    BusinessState.TARGET_FORGERY_ALERT: {
        "zh": "肖像侵权告警",
        "general_zh": "AI伪造告警",
        "emoji": "🔴",
        "hex": "#E63946",
        "bgr": (70, 57, 230),
    },
    BusinessState.UNRELATED_REAL: {
        "zh": "无关人物",
        "general_zh": "无关人物",
        "emoji": "⚪",
        "hex": "#8D99AE",
        "bgr": (174, 153, 141),
    },
    BusinessState.NON_TARGET_FORGERY: {
        "zh": "非目标人物伪造",
        "general_zh": "AI伪造告警",
        "emoji": "🟠",
        "hex": "#F77F00",
        "bgr": (0, 127, 247),
    },
    BusinessState.LOW_QUALITY_SKIP: {
        "zh": "低清免判",
        "general_zh": "低清免判",
        "emoji": "⚪",
        "hex": "#9CA3AF",
        "bgr": (175, 163, 156),
    },
    BusinessState.LOW_QUALITY_REVIEW: {
        "zh": "低清存疑复核",
        "general_zh": "低清存疑复核",
        "emoji": "🟡",
        "hex": "#EAB308",
        "bgr": (8, 179, 234),
    },
}

ForgerySubtype = Literal["REAL", "IDENTITY_SWAP", "REENACTMENT", "UNKNOWN"]
OperatingMode = Literal["strict_1pct", "balanced_5pct"]


@dataclass
class FrameDetection:
    """Single face detection + dual-size aligned crops + 6 face quality indicators."""

    frame_idx: int
    timestamp_sec: float
    bbox_xywh: np.ndarray  # shape (4,) float32 [x, y, w, h]
    landmarks_5x2: np.ndarray  # shape (5, 2) float32
    det_score: float
    min_side_px: float
    quality_6d: np.ndarray  # shape (6,) float32
    crop_112_rgb: Optional[np.ndarray] = None  # uint8 (112, 112, 3)
    crop_224_rgb: Optional[np.ndarray] = None  # uint8 (224, 224, 3)
    affine_224: Optional[np.ndarray] = None  # float64 (2, 3)


@dataclass
class TrackletFeatures:
    """Tracklet-level packed temporal features across T sampled frames."""

    track_id: int
    video_id: str
    fps: float
    total_video_frames: int
    frame_indices: np.ndarray  # (T,) int32
    timestamps_sec: np.ndarray  # (T,) float32
    bboxes_xywh: np.ndarray  # (T, 4) float32
    min_sides_px: np.ndarray  # (T,) float32
    q_t: np.ndarray  # (T, 6) float32
    z_cls: np.ndarray  # (T, D) float32/float16
    logits_bin: np.ndarray  # (T, 2) float32
    logits_type: np.ndarray  # (T, 3) float32
    id_jitter: np.ndarray  # (T,) float32
    e_t: Optional[np.ndarray] = None  # (T, 512) float32/float16
    e_mean: Optional[np.ndarray] = None  # (512,) float32
    det_scores: Optional[np.ndarray] = None  # (T,) float32
    landmarks: Optional[np.ndarray] = None  # (T, 5, 2) float32


@dataclass
class TemporalInterval:
    """Decoded contiguous suspicious forgery interval [t_start, t_end]."""

    t_start: float
    t_end: float
    duration: float
    peak_time: float
    peak_prob: float
    mean_prob: float
    start_frame: int
    end_frame: int
    subtype: ForgerySubtype = "IDENTITY_SWAP"

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_start": round(float(self.t_start), 3),
            "t_end": round(float(self.t_end), 3),
            "duration": round(float(self.duration), 3),
            "peak_time": round(float(self.peak_time), 3),
            "peak_prob": round(float(self.peak_prob), 4),
            "mean_prob": round(float(self.mean_prob), 4),
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
            "subtype": self.subtype,
        }


@dataclass
class TrackletDecision:
    """Final Stage-4 calibrated decision for a single face tracklet."""

    track_id: int
    state: BusinessState
    has_ref: bool
    id_match_prob: float
    id_cosine_mean: float
    id_cosine_max: float
    track_fake_prob: float
    forgery_subtype: ForgerySubtype
    frame_indices: np.ndarray
    timestamps_sec: np.ndarray
    bboxes_xywh: np.ndarray
    frame_probs: np.ndarray  # calibrated temporal probabilities (T,)
    raw_frame_probs: np.ndarray  # unsmoothed static frame probabilities (T,)
    quality_gate: np.ndarray  # (T,)
    abstain_mask: np.ndarray  # bool (T,)
    abstain_ratio: float
    intervals: list[TemporalInterval] = field(default_factory=list)
    peak_frame_idx: int = 0
    peak_time_sec: float = 0.0
    peak_prob: float = 0.0
    matched_identity: Optional[str] = None

    def to_summary_dict(self) -> dict[str, Any]:
        meta = STATE_DISPLAY_META[self.state]
        label = meta["zh"] if self.has_ref else meta["general_zh"]
        return {
            "track_id": int(self.track_id),
            "state": self.state.value,
            "state_label": f"{meta['emoji']} {label}",
            "has_ref": bool(self.has_ref),
            "id_match_prob": round(float(self.id_match_prob), 4),
            "id_cosine_mean": round(float(self.id_cosine_mean), 4),
            "id_cosine_max": round(float(self.id_cosine_max), 4),
            "track_fake_prob": round(float(self.track_fake_prob), 4),
            "forgery_subtype": self.forgery_subtype,
            "abstain_ratio": round(float(self.abstain_ratio), 4),
            "peak_frame_idx": int(self.peak_frame_idx),
            "peak_time_sec": round(float(self.peak_time_sec), 3),
            "peak_prob": round(float(self.peak_prob), 4),
            "intervals": [iv.to_dict() for iv in self.intervals],
            "matched_identity": self.matched_identity,
        }


@dataclass
class VideoVerificationReport:
    """Top-level verification output returned by FaceGuardEngine."""

    video_path: str
    video_name: str
    fps: float
    total_frames: int
    duration_sec: float
    has_ref: bool
    operating_mode: OperatingMode
    headline_verdict: str
    verdict_level: Literal["safe", "alert", "warn", "abstain"]
    tracklets: list[TrackletDecision]
    annotated_video_path: Optional[str] = None
    timeline_plot_path: Optional[str] = None
    heatmap_image_path: Optional[str] = None
    report_md_path: Optional[str] = None
    report_html_path: Optional[str] = None
    extra_meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_path": self.video_path,
            "video_name": self.video_name,
            "fps": round(float(self.fps), 3),
            "total_frames": int(self.total_frames),
            "duration_sec": round(float(self.duration_sec), 3),
            "has_ref": bool(self.has_ref),
            "operating_mode": self.operating_mode,
            "headline_verdict": self.headline_verdict,
            "verdict_level": self.verdict_level,
            "tracklets": [t.to_summary_dict() for t in self.tracklets],
            "annotated_video_path": self.annotated_video_path,
            "timeline_plot_path": self.timeline_plot_path,
            "heatmap_image_path": self.heatmap_image_path,
            "report_md_path": self.report_md_path,
            "report_html_path": self.report_html_path,
            "extra_meta": self.extra_meta,
        }
