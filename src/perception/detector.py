"""YuNet face detector wrapper supporting native resolution and fast downscaled detection."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Optional

import cv2
import numpy as np

from ..config import YUNET_DEFAULT_NMS_THRESHOLD, YUNET_DEFAULT_SCORE_THRESHOLD, YUNET_ONNX_PATH
from ..env_config import get_cache_root


class YuNetDetector:
    """Thread-safe wrapper around OpenCV's FaceDetectorYN (YuNet 2023mar)."""

    def __init__(
        self,
        model_path: Path | str = YUNET_ONNX_PATH,
        score_threshold: float = YUNET_DEFAULT_SCORE_THRESHOLD,
        nms_threshold: float = YUNET_DEFAULT_NMS_THRESHOLD,
        top_k: int = 5000,
        max_det_dim: Optional[int] = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"YuNet ONNX model not found: {self.model_path}")
        load_path = self.model_path
        # OpenCV's C++ ONNX parser on Windows cannot open non-ASCII paths (e.g., Chinese folders)
        if not str(load_path).isascii():
            ascii_cache = get_cache_root() / "weights" / load_path.name
            ascii_cache.parent.mkdir(parents=True, exist_ok=True)
            if not ascii_cache.is_file() or ascii_cache.stat().st_size != load_path.stat().st_size:
                shutil.copy2(load_path, ascii_cache)
            load_path = ascii_cache
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.top_k = int(top_k)
        self.max_det_dim = int(max_det_dim) if max_det_dim else None
        self._detector = cv2.FaceDetectorYN.create(
            str(load_path),
            "",
            (320, 320),
            self.score_threshold,
            self.nms_threshold,
            self.top_k,
        )
        self._current_input_size: tuple[int, int] = (320, 320)

    def detect(self, frame_bgr: np.ndarray) -> list[dict]:
        """Detect faces in frame_bgr and return bbox_xywh, landmarks_5x2, det_score in native coords."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        orig_h, orig_w = frame_bgr.shape[:2]
        scale = 1.0
        det_img = frame_bgr
        if self.max_det_dim is not None and max(orig_w, orig_h) > self.max_det_dim:
            scale = self.max_det_dim / float(max(orig_w, orig_h))
            det_w = max(32, int(round(orig_w * scale)))
            det_h = max(32, int(round(orig_h * scale)))
            det_img = cv2.resize(frame_bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
        else:
            det_w, det_h = orig_w, orig_h

        if self._current_input_size != (det_w, det_h):
            self._detector.setInputSize((det_w, det_h))
            self._current_input_size = (det_w, det_h)

        _, rows = self._detector.detect(det_img)
        if rows is None or len(rows) == 0:
            return []

        inv_scale = 1.0 / scale if scale != 1.0 else 1.0
        results: list[dict] = []
        for row in rows:
            bbox = row[:4].astype(np.float32) * inv_scale
            if bbox[2] <= 1.0 or bbox[3] <= 1.0:
                continue
            landmarks = row[4:14].reshape(5, 2).astype(np.float32) * inv_scale
            score = float(row[14])
            results.append(
                {
                    "bbox_xywh": bbox,
                    "landmarks_5x2": landmarks,
                    "det_score": score,
                }
            )
        return results
