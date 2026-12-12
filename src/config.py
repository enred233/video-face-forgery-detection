"""Central path, threshold, and model configuration for FaceGuard."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from .env_config import PROJECT_ROOT, get_cache_root, is_colab_runtime

CACHE_ROOT = get_cache_root()
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
GALLERY_DIR = PROJECT_ROOT / "gallery"
DATA_SAMPLE_DIR = PROJECT_ROOT / "data" / "FaceForensics++-sample"
BASELINE0_DIR = OUTPUTS_DIR / "yunet_b4_ffpp"
PRESETS_DIR = OUTPUTS_DIR / "presets"

YUNET_ONNX_PATH = MODELS_DIR / "yunet" / "face_detection_yunet_2023mar.onnx"
B4_WEIGHTS_PATH = MODELS_DIR / "deepfakebench_b4" / "effnb4_best.pth"
GEND_MODELS_DIR = MODELS_DIR / "gend_clip"
TRACK_TEMPO_MODELS_DIR = MODELS_DIR / "track_tempo"
ABLATION_MODELS_DIR = MODELS_DIR / "ablations"
CALIBRATION_DIR = MODELS_DIR / "calibration"
CALIBRATION_PARAMS_PATH = CALIBRATION_DIR / "calibration_params.json"


def resolve_weight_path(filename: str, subdirs: tuple[Path, ...] = ()) -> Path:
    """Resolve an ONNX/checkpoint file from workspace models/ or external D: cache."""
    candidates: list[Path] = []
    for sd in subdirs:
        candidates.append(sd / filename)
    candidates.extend([
        MODELS_DIR / "arcface" / filename,
        MODELS_DIR / "gend_clip" / filename,
        MODELS_DIR / "track_tempo" / filename,
        ABLATION_MODELS_DIR / "gend_clip" / filename,
        ABLATION_MODELS_DIR / "track_tempo" / filename,
        ABLATION_MODELS_DIR / filename,
        CACHE_ROOT / "weights" / filename,
    ])
    if is_colab_runtime():
        candidates.append(Path("/content/weights") / filename)
    for p in candidates:
        if p.is_file():
            return p
    return candidates[-1]


def get_arcface_onnx_path() -> Path:
    return resolve_weight_path("w600k_r50.onnx")


def get_gend_vitb16_onnx_path() -> Path:
    return resolve_weight_path("gend_vit_b16.onnx")


def get_gend_vitb16_int8_onnx_path() -> Path:
    """Resolve INT8 dynamically quantized GenD-CLIP ViT-B/16 ONNX model from external D: cache."""
    return resolve_weight_path("gend_vit_b16_int8.onnx")


def get_gend_vitb16_delta_path() -> Path:
    return resolve_weight_path("gend_vit_b16_delta.pt")


def get_track_tempo_ckpt_path(variant: str = "bigru_full") -> Path:
    return resolve_weight_path(f"track_tempo_{variant}.pt")


def get_ffmpeg_executable() -> str | None:
    """Locate an H.264-capable ffmpeg binary."""
    candidates = [
        os.environ.get("FFMPEG_EXE", ""),
        shutil.which("ffmpeg") or "",
        r"D:\conda_envs\faceguard\Library\bin\ffmpeg.exe",
        r"D:\conda_envs\faceguard\Scripts\ffmpeg.exe",
        "/usr/bin/ffmpeg",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return str(c)
    return None


def get_cjk_font_path(bold: bool = False) -> str | None:
    """Locate a Chinese-capable TrueType/OpenType font for video & plot rendering."""
    win_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidates = [
        os.environ.get("FACEGUARD_FONT_BOLD" if bold else "FACEGUARD_FONT", ""),
        str(win_fonts / ("msyhbd.ttc" if bold else "msyh.ttc")),
        str(win_fonts / "simhei.ttf"),
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return str(c)
    return None


# Fixed pipeline constants
YUNET_DEFAULT_SCORE_THRESHOLD = 0.85
YUNET_DEFAULT_NMS_THRESHOLD = 0.30
ABSTAIN_MIN_SIDE_PX = 48.0
DEFAULT_TARGET_INFER_FPS = 8.0
DEFAULT_MIN_DURATION_SEC = 0.5
DEFAULT_MERGE_GAP_SEC = 0.3
REFERENCE_DROPOUT_PROB = 0.50

# CLIP image normalization constants
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
