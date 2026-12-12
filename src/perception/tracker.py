"""Hungarian-matching multi-face tracklet builder using IoU + ArcFace appearance."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment


def bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    ax, ay, aw, ah = [float(v) for v in a]
    bx, by, bw, bh = [float(v) for v in b]
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = max(aw * ah + bw * bh - inter, 1e-8)
    return inter / union


def _center_dist_norm(a: np.ndarray, b: np.ndarray) -> float:
    ax, ay, aw, ah = [float(v) for v in a]
    bx, by, bw, bh = [float(v) for v in b]
    acx, acy = ax + aw * 0.5, ay + ah * 0.5
    bcx, bcy = bx + bw * 0.5, by + bh * 0.5
    diag = np.sqrt(max(aw * ah, 1.0)) + np.sqrt(max(bw * bh, 1.0))
    return float(np.hypot(acx - bcx, acy - bcy) / max(diag * 0.5, 1e-6))


@dataclass
class ActiveTrack:
    """Internal mutable tracklet buffer during online/offline association."""

    track_id: int
    last_frame_idx: int
    last_bbox: np.ndarray
    ema_emb: Optional[np.ndarray]
    frame_indices: list[int] = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)
    bboxes: list[np.ndarray] = field(default_factory=list)
    landmarks: list[np.ndarray] = field(default_factory=list)
    det_scores: list[float] = field(default_factory=list)
    min_sides: list[float] = field(default_factory=list)
    q_t_list: list[np.ndarray] = field(default_factory=list)
    embeddings: list[np.ndarray] = field(default_factory=list)
    crops_224: list[np.ndarray] = field(default_factory=list)
    extra: list[dict] = field(default_factory=list)

    def update(
        self,
        frame_idx: int,
        timestamp_sec: float,
        bbox_xywh: np.ndarray,
        landmarks_5x2: np.ndarray,
        det_score: float,
        q_6d: np.ndarray,
        emb: Optional[np.ndarray] = None,
        crop_224_rgb: Optional[np.ndarray] = None,
        extra: Optional[dict] = None,
    ) -> float:
        """Append observation to tracklet and return computed center velocity."""
        vel = 0.0
        if self.frame_indices:
            df = max(frame_idx - self.last_frame_idx, 1)
            px, py, pw, ph = [float(v) for v in self.last_bbox]
            cx, cy, cw, ch = [float(v) for v in bbox_xywh]
            pcx, pcy = px + pw * 0.5, py + ph * 0.5
            ccx, ccy = cx + cw * 0.5, cy + ch * 0.5
            scale = np.sqrt(max(cw * ch, 1.0))
            vel = float(np.clip(np.hypot(ccx - pcx, ccy - pcy) / (scale * df), 0.0, 2.0))

        q_updated = np.asarray(q_6d, dtype=np.float32).copy()
        q_updated[5] = vel

        self.last_frame_idx = int(frame_idx)
        self.last_bbox = np.asarray(bbox_xywh, dtype=np.float32).copy()
        self.frame_indices.append(int(frame_idx))
        self.timestamps.append(float(timestamp_sec))
        self.bboxes.append(self.last_bbox)
        self.landmarks.append(np.asarray(landmarks_5x2, dtype=np.float32).copy())
        self.det_scores.append(float(det_score))
        self.min_sides.append(float(min(bbox_xywh[2], bbox_xywh[3])))
        self.q_t_list.append(q_updated)
        if emb is not None:
            emb_f = np.asarray(emb, dtype=np.float32)
            self.embeddings.append(emb_f)
            if self.ema_emb is None:
                self.ema_emb = emb_f.copy()
            else:
                blended = 0.8 * self.ema_emb + 0.2 * emb_f
                norm = float(np.linalg.norm(blended))
                self.ema_emb = blended / max(norm, 1e-8)
        if crop_224_rgb is not None:
            self.crops_224.append(crop_224_rgb)
        if extra is not None:
            self.extra.append(extra)
        return vel


class FaceTracker:
    """IoU + ArcFace cosine Hungarian tracker for multi-face videos."""

    def __init__(
        self,
        fps: float = 30.0,
        max_age_sec: float = 1.0,
        min_affinity: float = 0.30,
        iou_weight: float = 0.45,
        app_weight: float = 0.40,
        dist_weight: float = 0.15,
    ) -> None:
        self.fps = float(max(fps, 1.0))
        self.max_age_frames = max(int(round(max_age_sec * self.fps)), 5)
        self.min_affinity = float(min_affinity)
        self.iou_weight = float(iou_weight)
        self.app_weight = float(app_weight)
        self.dist_weight = float(dist_weight)
        self._next_id = 1
        self._active: list[ActiveTrack] = []
        self._finished: list[ActiveTrack] = []

    def step(
        self,
        frame_idx: int,
        timestamp_sec: float,
        detections: list[dict],
        embeddings: Optional[np.ndarray] = None,
    ) -> list[int]:
        """Associate frame detections to active tracks; return assigned track_id per detection."""
        still_active: list[ActiveTrack] = []
        for trk in self._active:
            if frame_idx - trk.last_frame_idx <= self.max_age_frames:
                still_active.append(trk)
            else:
                self._finished.append(trk)
        self._active = still_active

        n_det = len(detections)
        if n_det == 0:
            return []

        assigned_ids = [-1] * n_det
        n_trk = len(self._active)

        if n_trk > 0:
            aff = np.zeros((n_trk, n_det), dtype=np.float32)
            for ti, trk in enumerate(self._active):
                for di, det in enumerate(detections):
                    iou = bbox_iou(trk.last_bbox, det["bbox_xywh"])
                    cdist = _center_dist_norm(trk.last_bbox, det["bbox_xywh"])
                    pos_score = float(np.exp(-0.8 * cdist))
                    if embeddings is not None and trk.ema_emb is not None:
                        cos_sim = float(np.clip(np.dot(trk.ema_emb, embeddings[di]), -1.0, 1.0))
                        app_score = 0.5 * (cos_sim + 1.0)
                        score = self.iou_weight * iou + self.app_weight * app_score + self.dist_weight * pos_score
                        # Guard against jumping to a totally different face with zero overlap
                        if iou < 0.05 and cos_sim < 0.35:
                            score = 0.0
                    else:
                        w_sum = max(self.iou_weight + self.dist_weight, 1e-6)
                        score = (self.iou_weight * iou + self.dist_weight * pos_score) / w_sum
                        if iou < 0.05 and cdist > 1.5:
                            score = 0.0
                    aff[ti, di] = score

            row_ind, col_ind = linear_sum_assignment(-aff)
            matched_det = set()
            for ti, di in zip(row_ind, col_ind):
                if aff[ti, di] >= self.min_affinity:
                    trk = self._active[ti]
                    det = detections[di]
                    emb = embeddings[di] if embeddings is not None else None
                    trk.update(
                        frame_idx=frame_idx,
                        timestamp_sec=timestamp_sec,
                        bbox_xywh=det["bbox_xywh"],
                        landmarks_5x2=det["landmarks_5x2"],
                        det_score=det["det_score"],
                        q_6d=det["quality_6d"],
                        emb=emb,
                        crop_224_rgb=det.get("crop_224_rgb"),
                        extra=det.get("extra"),
                    )
                    assigned_ids[di] = trk.track_id
                    matched_det.add(di)
        else:
            matched_det = set()

        for di, det in enumerate(detections):
            if di in matched_det:
                continue
            emb = embeddings[di] if embeddings is not None else None
            trk = ActiveTrack(
                track_id=self._next_id,
                last_frame_idx=int(frame_idx),
                last_bbox=np.asarray(det["bbox_xywh"], dtype=np.float32).copy(),
                ema_emb=emb.copy() if emb is not None else None,
            )
            self._next_id += 1
            trk.update(
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
                bbox_xywh=det["bbox_xywh"],
                landmarks_5x2=det["landmarks_5x2"],
                det_score=det["det_score"],
                q_6d=det["quality_6d"],
                emb=emb,
                crop_224_rgb=det.get("crop_224_rgb"),
                extra=det.get("extra"),
            )
            self._active.append(trk)
            assigned_ids[di] = trk.track_id

        return assigned_ids

    def finalize(self, min_length: int = 1) -> list[ActiveTrack]:
        """Return all tracks sorted by length (descending) then track_id."""
        all_tracks = self._finished + self._active
        kept = [t for t in all_tracks if len(t.frame_indices) >= min_length]
        kept.sort(key=lambda t: (-len(t.frame_indices), t.track_id))
        return kept


def interpolate_track_to_all_frames(
    sampled_frames: np.ndarray,
    sampled_bboxes: np.ndarray,
    sampled_probs: np.ndarray,
    total_frames: int,
    max_gap_frames: int = 15,
) -> dict[int, tuple[np.ndarray, float]]:
    """Linearly interpolate sampled tracklet bboxes & probabilities to dense frame indices.

    Only fills interior gaps <= max_gap_frames (plus 1-frame tail padding <= max_gap_frames//2)
    so absent faces never ghost onto frames where the person left the shot.
    """
    sf = np.asarray(sampled_frames, dtype=np.int32)
    sb = np.asarray(sampled_bboxes, dtype=np.float32)
    sp = np.asarray(sampled_probs, dtype=np.float32)
    dense: dict[int, tuple[np.ndarray, float]] = {}
    if len(sf) == 0:
        return dense

    order = np.argsort(sf)
    sf, sb, sp = sf[order], sb[order], sp[order]

    for i in range(len(sf)):
        f0 = int(sf[i])
        if 0 <= f0 < total_frames:
            dense[f0] = (sb[i].copy(), float(sp[i]))
        if i + 1 < len(sf):
            f1 = int(sf[i + 1])
            gap = f1 - f0
            if 1 < gap <= max_gap_frames:
                for f in range(f0 + 1, f1):
                    if 0 <= f < total_frames:
                        alpha = (f - f0) / float(gap)
                        box = (1.0 - alpha) * sb[i] + alpha * sb[i + 1]
                        prob = (1.0 - alpha) * float(sp[i]) + alpha * float(sp[i + 1])
                        dense[f] = (box.astype(np.float32), float(prob))
    return dense
