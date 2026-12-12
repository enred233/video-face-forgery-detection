"""Stage 1 perception: YuNet detection, dual-size alignment, 6 face quality indicators, ArcFace, and tracking."""

from .align import ARCFACE_112_DST, GEND_224_DST, align_face_dual, fit_similarity_no_reflection
from .arcface import ArcFaceEmbedder, compute_identity_signals
from .detector import YuNetDetector
from .quality import compute_laplacian_sharpness, compute_quality_6d, compute_yaw_asymmetry
from .tracker import FaceTracker, interpolate_track_to_all_frames

__all__ = [
    "ARCFACE_112_DST",
    "GEND_224_DST",
    "ArcFaceEmbedder",
    "FaceTracker",
    "YuNetDetector",
    "align_face_dual",
    "compute_identity_signals",
    "compute_laplacian_sharpness",
    "compute_quality_6d",
    "compute_yaw_asymmetry",
    "fit_similarity_no_reflection",
    "interpolate_track_to_all_frames",
]
