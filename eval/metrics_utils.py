"""Shared statistical metrics: Bootstrap 95% CI, AP@tIoU, Flips/min, Macro-F1, TPR@FPR."""

from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import auc, f1_score, roc_auc_score, roc_curve


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float(0.5 * (fpr[idx] + fnr[idx]))


def compute_tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float) -> float:
    """Compute Neyman-Pearson interpolated TPR at `target_fpr` via `np.interp`.

    Collapses vertical ties at identical FPR values to their upper TPR envelope before
    piecewise-linear interpolation, eliminating discrete step jumps on tied scores.
    """
    fpr, tpr, _ = roc_curve(y_true, y_score, drop_intermediate=False)
    unique_fpr, inv = np.unique(fpr, return_inverse=True)
    max_tpr = np.zeros_like(unique_fpr, dtype=np.float64)
    np.maximum.at(max_tpr, inv, tpr)
    max_tpr = np.maximum.accumulate(max_tpr)
    return float(np.clip(np.interp(float(target_fpr), unique_fpr, max_tpr), 0.0, 1.0))


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Video-level stratified/paired bootstrap 95% confidence interval."""
    yt = np.asarray(y_true)
    ys = np.asarray(y_score)
    point = float(metric_fn(yt, ys))
    rng = np.random.default_rng(seed)
    n = len(yt)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(yt[idx])) < 2:
            continue
        vals.append(float(metric_fn(yt[idx], ys[idx])))
    if not vals:
        return {"mean": point, "ci_low": point, "ci_high": point}
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "mean": round(point, 5),
        "ci_low": round(float(lo), 5),
        "ci_high": round(float(hi), 5),
    }


def segment_tiou(pred_span: tuple[float, float], gt_span: tuple[float, float]) -> float:
    ps, pe = pred_span
    gs, ge = gt_span
    inter = max(0.0, min(pe, ge) - max(ps, gs))
    union = max(pe - ps, 0.0) + max(ge - gs, 0.0) - inter
    return inter / max(union, 1e-8)


def compute_temporal_ap(
    predictions: list[dict],
    ground_truths: dict[str, tuple[float, float]],
    iou_thresh: float = 0.5,
) -> float:
    """Compute segment-level Average Precision at tIoU >= iou_thresh.

    Each entry in predictions: {'video_id': str, 't_start': float, 't_end': float, 'score': float}.
    Each video in ground_truths has one tampered span (t_start, t_end).
    """
    n_gt = len(ground_truths)
    if n_gt == 0:
        return 0.0
    preds_sorted = sorted(predictions, key=lambda x: x["score"], reverse=True)
    matched: set[str] = set()
    tp = np.zeros((len(preds_sorted),), dtype=np.float64)
    fp = np.zeros((len(preds_sorted),), dtype=np.float64)

    for i, p in enumerate(preds_sorted):
        vid = p["video_id"]
        if vid in ground_truths and vid not in matched:
            iou = segment_tiou((p["t_start"], p["t_end"]), ground_truths[vid])
            if iou >= iou_thresh:
                tp[i] = 1.0
                matched.add(vid)
                continue
        fp[i] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    rec = tp_cum / float(n_gt)
    prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-8)

    # Standard 101-point or step-envelope AP
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[1.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_flips_per_min(binary_preds: np.ndarray, duration_sec: float) -> float:
    b = np.asarray(binary_preds, dtype=np.int32)
    if len(b) <= 1 or duration_sec <= 0:
        return 0.0
    flips = int(np.sum(b[1:] != b[:-1]))
    return float(flips) / (duration_sec / 60.0)


def compute_aurc(risks: np.ndarray, scores_for_selection: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute Risk-Coverage curve & AURC sorted by descending selection confidence."""
    order = np.argsort(-scores_for_selection)
    sorted_r = np.asarray(risks, dtype=np.float64)[order]
    n = len(sorted_r)
    if n == 0:
        return 0.0, np.array([1.0]), np.array([0.0])
    cov = np.arange(1, n + 1, dtype=np.float64) / float(n)
    cum_risk = np.cumsum(sorted_r) / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(auc(cov, cum_risk))
    return aurc, cov, cum_risk


def bootstrap_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict[str, float]:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    point = float(f1_score(yt, yp, average="macro", zero_division=0))
    rng = np.random.default_rng(seed)
    n = len(yt)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(float(f1_score(yt[idx], yp[idx], average="macro", zero_division=0)))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"mean": round(point, 5), "ci_low": round(float(lo), 5), "ci_high": round(float(hi), 5)}
