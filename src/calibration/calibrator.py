"""Temperature scaling, ECE computation, and validation-set FPR quantile threshold calibration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize


def sigmoid_np(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable sigmoid over scalar or numpy array."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    pos = arr >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    exp_x = np.exp(arr[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return float(out) if np.ndim(x) == 0 else out.astype(np.float32)


def softmax_binary_fake_prob(logits_bin: np.ndarray) -> np.ndarray:
    """Convert `(..., 2)` `[real, fake]` binary logits into numerically stable fake probabilities."""
    lb = np.asarray(logits_bin, dtype=np.float64)
    lb = lb - lb.max(axis=-1, keepdims=True)
    exp_lb = np.exp(lb)
    return (exp_lb[..., 1] / np.maximum(exp_lb.sum(axis=-1), 1e-8)).astype(np.float32)


def top_k_mean_prob(probs: np.ndarray, top_ratio: float = 0.20) -> float:
    """Compute top-k% mean probability pooling for track-level or window-level aggregation."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    if len(p) == 0:
        return 0.0
    k = max(1, int(np.ceil(float(np.clip(top_ratio, 1e-3, 1.0)) * len(p))))
    return float(np.sort(p)[-k:].mean())


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute 15-bin Expected Calibration Error (ECE) for binary probabilities."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    if len(p) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(p))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        conf = float(p[mask].mean())
        acc = float(y[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def compute_reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> list[dict[str, Any]]:
    """Compute per-bin calibration stats for Reliability Diagram plotting."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(bins[i]), float(bins[i + 1])
        mask = (p >= lo) & (p <= hi) if i == n_bins - 1 else (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        rows.append(
            {
                "bin_low": lo,
                "bin_high": hi,
                "bin_center": 0.5 * (lo + hi),
                "count": cnt,
                "mean_confidence": float(p[mask].mean()) if cnt > 0 else None,
                "empirical_positive_rate": float(y[mask].mean()) if cnt > 0 else None,
            }
        )
    return rows


def fit_temperature_scaling(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Fit scalar temperature T > 0 by minimizing binary NLL on validation logits."""
    z = np.asarray(logits, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    if len(z) == 0:
        return {"temperature": 1.0, "nll_before": 0.0, "nll_after": 0.0, "ece_before": 0.0, "ece_after": 0.0}

    def nll_for_log_t(log_t: np.ndarray) -> float:
        t = float(np.exp(np.clip(log_t[0], -3.0, 3.0)))
        scaled = z / t
        # Stable BCE from logits: max(x, 0) - x * y + log(1 + exp(-|x|))
        loss = np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))
        return float(loss.mean())

    p_before = sigmoid_np(z)
    nll_before = nll_for_log_t(np.array([0.0]))
    ece_before = compute_ece(p_before, y)

    res = minimize(nll_for_log_t, x0=np.array([0.0]), method="L-BFGS-B", bounds=[(-2.5, 2.5)])
    best_t = float(np.exp(res.x[0]))
    p_after = sigmoid_np(z / best_t)
    nll_after = float(res.fun)
    ece_after = compute_ece(p_after, y)

    return {
        "temperature": round(best_t, 5),
        "nll_before": round(nll_before, 6),
        "nll_after": round(nll_after, 6),
        "ece_before": round(ece_before, 6),
        "ece_after": round(ece_after, 6),
        "brier_before": round(float(np.mean((p_before - y) ** 2)), 6),
        "brier_after": round(float(np.mean((p_after - y) ** 2)), 6),
    }


def fit_neyman_pearson_threshold(neg_scores: np.ndarray, target_fpr: float) -> float:
    """Select threshold tau at the (1 - target_fpr) quantile on negative validation samples."""
    neg = np.asarray(neg_scores, dtype=np.float64).ravel()
    if len(neg) == 0:
        return 0.5
    q = float(np.clip(1.0 - target_fpr, 0.0, 1.0))
    tau = float(np.quantile(neg, q, method="higher"))
    return float(np.clip(tau, 0.01, 0.99))


@dataclass
class CalibrationParams:
    """Persisted Stage-4 calibration & threshold parameters."""

    temp_fake: float = 1.0
    temp_id: float = 1.0
    tau_high_strict_1pct: float = 0.72
    tau_high_balanced_5pct: float = 0.50
    hysteresis_low_ratio: float = 0.65
    tau_id_match: float = 0.50
    min_side_px: float = 48.0
    tau_quality_gate: float = 0.25
    abstain_track_ratio: float = 0.70
    min_duration_sec: float = 0.50
    merge_gap_sec: float = 0.30
    metrics_summary: dict[str, Any] | None = None

    def get_thresholds(self, operating_mode: str = "balanced_5pct") -> tuple[float, float]:
        tau_high = self.tau_high_strict_1pct if operating_mode == "strict_1pct" else self.tau_high_balanced_5pct
        tau_low = float(np.clip(tau_high * self.hysteresis_low_ratio, 0.05, tau_high))
        return float(tau_high), tau_low

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: Path | str) -> "CalibrationParams":
        p = Path(path)
        if not p.is_file():
            return cls()
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls(**data)
