"""Dual-threshold hysteresis interval decoding & five-state business matrix decision."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..schemas import (
    BusinessState,
    ForgerySubtype,
    OperatingMode,
    TemporalInterval,
    TrackletDecision,
    TrackletFeatures,
    VideoVerificationReport,
)
from .calibrator import CalibrationParams, sigmoid_np


def decode_hysteresis_intervals(
    timestamps_sec: np.ndarray,
    frame_indices: np.ndarray,
    probs: np.ndarray,
    tau_high: float,
    tau_low: float,
    min_duration_sec: float = 0.50,
    merge_gap_sec: float = 0.30,
    valid_mask: Optional[np.ndarray] = None,
    subtype: ForgerySubtype = "IDENTITY_SWAP",
) -> list[TemporalInterval]:
    """Decode contiguous forgery intervals [t_start, t_end] using dual-threshold hysteresis.

    A segment becomes active when prob >= tau_high and stays active while prob >= tau_low.
    Nearby segments separated by <= merge_gap_sec are merged, and segments shorter than
    min_duration_sec are filtered out (unless a 1-frame burst spans >= min_duration_sec
    between adjacent sampled timestamps).
    """
    ts = np.asarray(timestamps_sec, dtype=np.float64)
    fi = np.asarray(frame_indices, dtype=np.int32)
    p = np.asarray(probs, dtype=np.float64)
    T = len(ts)
    if T == 0:
        return []

    if valid_mask is None:
        valid = np.ones((T,), dtype=bool)
    else:
        valid = np.asarray(valid_mask, dtype=bool)

    active = np.zeros((T,), dtype=bool)
    in_seg = False
    for i in range(T):
        if not valid[i]:
            # Keep current state through brief masked dips if above tau_low
            if in_seg and p[i] < tau_low:
                in_seg = False
            active[i] = in_seg
            continue
        if not in_seg:
            if p[i] >= tau_high:
                in_seg = True
        else:
            if p[i] < tau_low:
                in_seg = False
        active[i] = in_seg

    # Extract raw [start_idx, end_idx] spans
    raw_spans: list[tuple[int, int]] = []
    i = 0
    while i < T:
        if active[i]:
            j = i
            while j + 1 < T and active[j + 1]:
                j += 1
            raw_spans.append((i, j))
            i = j + 1
        else:
            i += 1

    if not raw_spans:
        return []

    # Merge spans separated by <= merge_gap_sec
    merged: list[tuple[int, int]] = [raw_spans[0]]
    for s, e in raw_spans[1:]:
        prev_s, prev_e = merged[-1]
        if ts[s] - ts[prev_e] <= merge_gap_sec:
            merged[-1] = (prev_s, e)
        else:
            merged.append((s, e))

    # Estimate frame step for single-sample duration lower bound
    dt = float(np.median(np.diff(ts))) if T > 1 else 0.1
    intervals: list[TemporalInterval] = []
    for s, e in merged:
        # Must actually have reached tau_high at least once inside span
        if float(p[s : e + 1].max()) < tau_high:
            continue
        t_start = float(ts[s])
        t_end = float(ts[e])
        dur = max(t_end - t_start, dt)
        if dur < min_duration_sec and (e - s + 1) < 2:
            continue
        if (t_end - t_start) < min_duration_sec and T > 1:
            # Allow if covered span + half step >= min_duration_sec, otherwise discard short spike
            if (t_end - t_start + 0.5 * dt) < min_duration_sec:
                continue
        seg_p = p[s : e + 1]
        rel_peak = int(np.argmax(seg_p))
        peak_idx = s + rel_peak
        intervals.append(
            TemporalInterval(
                t_start=t_start,
                t_end=t_end,
                duration=t_end - t_start,
                peak_time=float(ts[peak_idx]),
                peak_prob=float(seg_p[rel_peak]),
                mean_prob=float(seg_p.mean()),
                start_frame=int(fi[s]),
                end_frame=int(fi[e]),
                subtype=subtype,
            )
        )
    return intervals


def classify_tracklet_decision(
    track: TrackletFeatures,
    frame_logits: np.ndarray,
    id_match_logit: float,
    type_logits: np.ndarray,
    quality_gate: np.ndarray,
    id_cos_mean: float,
    id_cos_max: float,
    has_ref: bool,
    calib: CalibrationParams,
    operating_mode: OperatingMode = "balanced_5pct",
    raw_frame_probs: Optional[np.ndarray] = None,
) -> TrackletDecision:
    """Apply Stage-4 calibration, abstain guard, hysteresis decoding, and 5-state mapping."""
    tau_high, tau_low = calib.get_thresholds(operating_mode)
    cal_probs = np.asarray(sigmoid_np(frame_logits / max(calib.temp_fake, 1e-4)), dtype=np.float32)

    if raw_frame_probs is None:
        # Softmax over static binary logits
        lb = track.logits_bin.astype(np.float64)
        lb = lb - lb.max(axis=-1, keepdims=True)
        exp_lb = np.exp(lb)
        raw_p = (exp_lb[:, 1] / np.maximum(exp_lb.sum(axis=-1), 1e-8)).astype(np.float32)
    else:
        raw_p = np.asarray(raw_frame_probs, dtype=np.float32)

    abstain_mask = (track.min_sides_px < calib.min_side_px) | (quality_gate < calib.tau_quality_gate)
    abstain_ratio = float(abstain_mask.mean()) if len(abstain_mask) > 0 else 1.0
    valid_mask = ~abstain_mask

    # Subtype prediction from 3-class head: 0=REAL, 1=IDENTITY_SWAP, 2=REENACTMENT
    t_logits = np.asarray(type_logits, dtype=np.float64).ravel()
    swap_vs_reenact = "IDENTITY_SWAP" if t_logits[1] >= t_logits[2] else "REENACTMENT"

    intervals = decode_hysteresis_intervals(
        timestamps_sec=track.timestamps_sec,
        frame_indices=track.frame_indices,
        probs=cal_probs,
        tau_high=tau_high,
        tau_low=tau_low,
        min_duration_sec=calib.min_duration_sec,
        merge_gap_sec=calib.merge_gap_sec,
        valid_mask=valid_mask,
        subtype=swap_vs_reenact,
    )

    # Track-level forgery probability: top-20% mean on valid frames (or max localized interval mean)
    pool_probs = cal_probs[valid_mask] if valid_mask.any() else cal_probs
    k = max(1, int(np.ceil(0.20 * len(pool_probs))))
    track_fake_prob = float(np.sort(pool_probs)[-k:].mean()) if len(pool_probs) > 0 else 0.0
    if intervals:
        track_fake_prob = max(track_fake_prob, max(float(iv.mean_prob) for iv in intervals))
    is_fake = (len(intervals) > 0) or (track_fake_prob >= tau_high and valid_mask.any())

    # Supervised calibrated identity match probability (never hardcoded 0.6)
    id_match_prob = float(sigmoid_np(float(id_match_logit) / max(calib.temp_id, 1e-4))) if has_ref else 0.0
    is_target = bool(has_ref and id_match_prob >= calib.tau_id_match)

    # Peak frame (for key evidence frame heatmap)
    if len(cal_probs) > 0:
        if valid_mask.any():
            masked_p = np.where(valid_mask, cal_probs, -1.0)
            peak_rel = int(np.argmax(masked_p))
        else:
            peak_rel = int(np.argmax(cal_probs))
        peak_frame_idx = int(track.frame_indices[peak_rel])
        peak_time_sec = float(track.timestamps_sec[peak_rel])
        peak_prob = float(cal_probs[peak_rel])
    else:
        peak_frame_idx, peak_time_sec, peak_prob = 0, 0.0, 0.0

    # Five-state business matrix assignment
    if abstain_ratio >= calib.abstain_track_ratio:
        if track_fake_prob >= tau_high:
            state = BusinessState.LOW_QUALITY_REVIEW
        else:
            state = BusinessState.LOW_QUALITY_SKIP
    elif not has_ref:
        state = BusinessState.TARGET_FORGERY_ALERT if is_fake else BusinessState.TARGET_REAL
    else:
        if is_target and not is_fake:
            state = BusinessState.TARGET_REAL
        elif is_target and is_fake:
            state = BusinessState.TARGET_FORGERY_ALERT
        elif (not is_target) and (not is_fake):
            state = BusinessState.UNRELATED_REAL
        else:
            state = BusinessState.NON_TARGET_FORGERY

    subtype: ForgerySubtype = swap_vs_reenact if is_fake else "REAL"

    return TrackletDecision(
        track_id=track.track_id,
        state=state,
        has_ref=has_ref,
        id_match_prob=id_match_prob,
        id_cosine_mean=float(id_cos_mean),
        id_cosine_max=float(id_cos_max),
        track_fake_prob=track_fake_prob,
        forgery_subtype=subtype,
        frame_indices=track.frame_indices,
        timestamps_sec=track.timestamps_sec,
        bboxes_xywh=track.bboxes_xywh,
        frame_probs=cal_probs,
        raw_frame_probs=raw_p,
        quality_gate=quality_gate,
        abstain_mask=abstain_mask,
        abstain_ratio=abstain_ratio,
        intervals=intervals,
        peak_frame_idx=peak_frame_idx,
        peak_time_sec=peak_time_sec,
        peak_prob=peak_prob,
    )


def _fmt_mmss(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


def summarize_video_verdict(
    video_path: str,
    video_name: str,
    fps: float,
    total_frames: int,
    has_ref: bool,
    operating_mode: OperatingMode,
    decisions: list[TrackletDecision],
) -> VideoVerificationReport:
    """Produce a concise Chinese headline verdict & structured VideoVerificationReport."""
    duration_sec = float(total_frames) / max(float(fps), 1.0)
    if not decisions:
        return VideoVerificationReport(
            video_path=video_path,
            video_name=video_name,
            fps=fps,
            total_frames=total_frames,
            duration_sec=duration_sec,
            has_ref=has_ref,
            operating_mode=operating_mode,
            headline_verdict="⚪ 未在视频中检测到满足清晰度的人脸轨迹，无法执行鉴伪核验。",
            verdict_level="abstain",
            tracklets=[],
        )

    alerts = [d for d in decisions if d.state == BusinessState.TARGET_FORGERY_ALERT]
    non_target_fakes = [d for d in decisions if d.state == BusinessState.NON_TARGET_FORGERY]
    target_reals = [d for d in decisions if d.state == BusinessState.TARGET_REAL]
    reviews = [d for d in decisions if d.state == BusinessState.LOW_QUALITY_REVIEW]

    if alerts:
        top = max(alerts, key=lambda d: d.track_fake_prob)
        subtype_zh = "AI 身份替换冒用" if top.forgery_subtype == "IDENTITY_SWAP" else "AI 表情/口型篡改"
        if top.intervals:
            iv_texts = [
                f"{_fmt_mmss(iv.t_start)}–{_fmt_mmss(iv.t_end)}（{iv.duration:.1f}s）"
                for iv in top.intervals
            ]
            iv_str = "、".join(iv_texts)
        else:
            iv_str = f"峰值时刻 {_fmt_mmss(top.peak_time_sec)}"
        prefix = "⚠️ 检出目标人物肖像侵权风险！" if has_ref else "⚠️ 检出 AI 人脸伪造风险！"
        headline = f"{prefix} 可疑时间段：{iv_str}（最高概率 {top.track_fake_prob:.3f}，倾向：{subtype_zh}）。"
        level = "alert"
    elif non_target_fakes:
        top = max(non_target_fakes, key=lambda d: d.track_fake_prob)
        headline = (
            f"🟠 目标人物未见被侵权伪造；画面中另有非目标人物存在高伪造风险"
            f"（轨迹 #{top.track_id}，概率 {top.track_fake_prob:.3f}），已隔离未触发本人误警。"
        )
        level = "warn"
    elif target_reals:
        top = max(target_reals, key=lambda d: len(d.frame_indices))
        valid_sel = ~top.abstain_mask if len(top.abstain_mask) == len(top.frame_probs) else np.ones_like(top.frame_probs, dtype=bool)
        mean_p = float(top.frame_probs[valid_sel].mean()) if valid_sel.any() else top.track_fake_prob
        if has_ref:
            headline = f"🟢 核验通过：确认目标人物真实出镜（伪造风险均值 {mean_p:.3f}），其余路人已自动静默。"
        else:
            headline = f"🟢 核验通过：画面清晰人脸轨迹均为真实出镜（伪造风险均值 {mean_p:.3f}）。"
        level = "safe"
    elif reviews:
        top = max(reviews, key=lambda d: d.track_fake_prob)
        headline = f"🟡 轨迹画质过低（小脸/模糊占比 {top.abstain_ratio:.0%}）但含存疑信号（{top.track_fake_prob:.3f}），建议人工复核。"
        level = "abstain"
    else:
        headline = "⚪ 未发现受保护目标人物或清晰度不足（低清免强判略过）。"
        level = "abstain"

    return VideoVerificationReport(
        video_path=video_path,
        video_name=video_name,
        fps=fps,
        total_frames=total_frames,
        duration_sec=duration_sec,
        has_ref=has_ref,
        operating_mode=operating_mode,
        headline_verdict=headline,
        verdict_level=level,
        tracklets=decisions,
    )
