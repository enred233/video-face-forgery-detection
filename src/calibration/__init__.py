"""Stage 4: Temperature scaling, validation FPR quantile thresholds, low-quality abstain, and dual-threshold interval decoding."""

from .calibrator import (
    CalibrationParams,
    compute_ece,
    compute_reliability_bins,
    fit_neyman_pearson_threshold,
    fit_temperature_scaling,
    sigmoid_np,
)
from .decision import (
    classify_tracklet_decision,
    decode_hysteresis_intervals,
    summarize_video_verdict,
)

__all__ = [
    "CalibrationParams",
    "classify_tracklet_decision",
    "compute_ece",
    "compute_reliability_bins",
    "decode_hysteresis_intervals",
    "fit_neyman_pearson_threshold",
    "fit_temperature_scaling",
    "sigmoid_np",
    "summarize_video_verdict",
]
