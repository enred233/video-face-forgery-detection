"""Stage 2A & Stage 3 neural models: GenD-CLIP, TrackTempoNet, and spatial explainability."""

from .explain import compute_forgery_heatmap, overlay_heatmap_on_face
from .gend_clip import (
    GEND_TYPE_LABELS,
    GenDCLIP,
    GenDLoss,
    PairedSymmetricAugmentor,
    preprocess_224_batch,
)
from .track_tempo import TempoLoss, TrackTempoNet

__all__ = [
    "GEND_TYPE_LABELS",
    "GenDCLIP",
    "GenDLoss",
    "PairedSymmetricAugmentor",
    "TempoLoss",
    "TrackTempoNet",
    "compute_forgery_heatmap",
    "overlay_heatmap_on_face",
    "preprocess_224_batch",
]
