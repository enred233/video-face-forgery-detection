"""6 face quality indicators (area, confidence, sharpness, yaw, alignment residual, velocity) for frame weighting."""

from __future__ import annotations

import cv2
import numpy as np


def compute_laplacian_sharpness(crop_rgb: np.ndarray) -> float:
    """Compute bounded log-variance of Laplacian sharpness on an aligned face crop."""
    if crop_rgb is None or crop_rgb.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return float(np.clip(np.log1p(max(lap_var, 0.0)) / 10.0, 0.0, 1.5))


def compute_yaw_asymmetry(landmarks_5x2: np.ndarray) -> float:
    """Estimate head yaw asymmetry in [0, 1] from 5-point facial landmarks."""
    pts = np.asarray(landmarks_5x2, dtype=np.float64).reshape(5, 2)
    left_eye, right_eye, nose, left_mouth, right_mouth = pts

    eye_mid_dist = max(float(np.linalg.norm(right_eye - left_eye)), 1e-6)
    d_nose_le = float(np.linalg.norm(nose - left_eye))
    d_nose_re = float(np.linalg.norm(nose - right_eye))
    eye_asym = abs(d_nose_le - d_nose_re) / (d_nose_le + d_nose_re + 1e-6)

    d_nose_lm = float(np.linalg.norm(nose - left_mouth))
    d_nose_rm = float(np.linalg.norm(nose - right_mouth))
    mouth_asym = abs(d_nose_lm - d_nose_rm) / (d_nose_lm + d_nose_rm + 1e-6)

    # Also check nose horizontal offset relative to eye span
    eye_center_x = 0.5 * (left_eye[0] + right_eye[0])
    proj_asym = abs(nose[0] - eye_center_x) / eye_mid_dist

    score = 0.4 * eye_asym + 0.3 * mouth_asym + 0.3 * proj_asym
    return float(np.clip(score, 0.0, 1.0))


def compute_quality_6d(
    bbox_xywh: np.ndarray,
    frame_wh: tuple[int, int],
    det_score: float,
    crop_112_rgb: np.ndarray,
    landmarks_5x2: np.ndarray,
    lstsq_residual: float,
    center_velocity: float = 0.0,
) -> np.ndarray:
    """Return bounded float32 vector of 6 face quality indicators q_t.

    Dimensions:
        0: area_ratio          = (w * h) / (frame_w * frame_h) in [0, 1]
        1: det_score           = YuNet confidence in [0, 1]
        2: laplacian_sharpness = log1p(var(Laplacian)) / 10 in [0, 1.5]
        3: yaw_asymmetry       = 5-point yaw asymmetry in [0, 1]
        4: lstsq_residual      = normalized similarity alignment RMSE in [0, 1]
        5: center_velocity     = frame-to-frame normalized center shift in [0, 2]
    """
    fw, fh = max(int(frame_wh[0]), 1), max(int(frame_wh[1]), 1)
    _, _, bw, bh = [float(v) for v in bbox_xywh]
    area_ratio = float(np.clip((max(bw, 0.0) * max(bh, 0.0)) / float(fw * fh), 0.0, 1.0))
    det_s = float(np.clip(det_score, 0.0, 1.0))
    sharp = compute_laplacian_sharpness(crop_112_rgb)
    yaw = compute_yaw_asymmetry(landmarks_5x2)
    res = float(np.clip(lstsq_residual, 0.0, 1.0))
    vel = float(np.clip(center_velocity, 0.0, 2.0))
    vec = np.array([area_ratio, det_s, sharp, yaw, res, vel], dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=1.0, neginf=0.0)
