"""Five-point no-reflection similarity alignment for dual-scale crops (112x112 & 224x224)."""

from __future__ import annotations

import cv2
import numpy as np

# Standard ArcFace 112x112 5-point destination landmarks
# Order: image-left eye, image-right eye, nose tip, image-left mouth, image-right mouth
ARCFACE_112_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)

# 1.3x expanded 224x224 destination landmarks (matches GenD / DeepfakeBench 1.3x margin)
# Derived consistently with scripts/infer_yunet_b4.py:
#   (ARCFACE_112_DST * (224 / 112) + 224 * 0.15) / 1.3
GEND_224_DST = (ARCFACE_112_DST * (224.0 / 112.0) + 224.0 * 0.15) / 1.3


def fit_similarity_no_reflection(
    src_points: np.ndarray,
    dst_points: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Fit 2x3 no-reflection similarity transform via least squares and return residual.

    Parameterizes M = [[a, -b, tx], [b, a, ty]] and solves A @ [a, b, tx, ty] = dst.
    Returns (M_2x3, normalized_rmse_residual).
    """
    src = np.asarray(src_points, dtype=np.float64).reshape(5, 2)
    dst = np.asarray(dst_points, dtype=np.float64).reshape(5, 2)
    x, y = src[:, 0], src[:, 1]
    A = np.zeros((10, 4), dtype=np.float64)
    A[0::2] = np.stack([x, -y, np.ones(5), np.zeros(5)], axis=1)
    A[1::2] = np.stack([y, x, np.zeros(5), np.ones(5)], axis=1)
    params, _, _, _ = np.linalg.lstsq(A, dst.ravel(), rcond=None)
    a, b, tx, ty = params
    M = np.array([[a, -b, tx], [b, a, ty]], dtype=np.float64)
    pred = A @ params
    rmse = float(np.sqrt(np.mean((pred - dst.ravel()) ** 2)))
    scale_norm = float(np.max(dst) - np.min(dst) + 1e-6)
    return M, rmse / scale_norm


def align_face_dual(
    frame_bgr: np.ndarray,
    landmarks_5x2: np.ndarray,
    return_112: bool = True,
    return_224: bool = True,
) -> dict[str, np.ndarray | float | None]:
    """Align a detected face into 112x112 (ArcFace) and 224x224 1.3x (GenD-CLIP) RGB crops."""
    pts = np.asarray(landmarks_5x2, dtype=np.float64).reshape(5, 2)
    m_112, res_112 = fit_similarity_no_reflection(pts, ARCFACE_112_DST)

    crop_112_rgb = None
    if return_112:
        warped_112 = cv2.warpAffine(
            frame_bgr,
            m_112,
            (112, 112),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        crop_112_rgb = cv2.cvtColor(warped_112, cv2.COLOR_BGR2RGB)

    crop_224_rgb = None
    m_224 = None
    if return_224:
        m_224, _ = fit_similarity_no_reflection(pts, GEND_224_DST)
        warped_224 = cv2.warpAffine(
            frame_bgr,
            m_224,
            (224, 224),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        crop_224_rgb = cv2.cvtColor(warped_224, cv2.COLOR_BGR2RGB)

    return {
        "crop_112_rgb": crop_112_rgb,
        "crop_224_rgb": crop_224_rgb,
        "affine_112": m_112,
        "affine_224": m_224,
        "lstsq_residual": float(res_112),
    }
