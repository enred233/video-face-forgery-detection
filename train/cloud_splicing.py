"""Generate pixel-aligned seamless local splicing videos with 5-frame cosine transitions."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from data_tools.splits import get_ffpp_clip_split_map, parse_ffpp_identity

METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")


def _cosine_weights(total_len: int, start: int, end: int, fade: int = 5) -> np.ndarray:
    """Return per-frame blend weight w in [0, 1] with 5-frame cosine transitions."""
    w = np.zeros((total_len,), dtype=np.float32)
    w[start : end + 1] = 1.0
    if fade > 1 and (end - start + 1) >= 2 * fade:
        for k in range(fade):
            alpha = 0.5 * (1.0 - math.cos(math.pi * (k + 0.5) / fade))
            w[start + k] = alpha
            w[end - k] = alpha
    return w


def _write_h264(frames_bgr: list[np.ndarray], out_path: Path, fps: float) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    tmp = out_path.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps:.3f}",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for fr in frames_bgr:
            proc.stdin.write(np.ascontiguousarray(fr).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {out_path}")
        tmp.replace(out_path)
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
        tmp.unlink(missing_ok=True)


def _read_all_frames(path: Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames, fps


def build_spliced_clip(
    orig_path: Path,
    fake_path: Path,
    out_path: Path,
    method: str,
    clip_stem: str,
    rng: np.random.Generator,
    min_target_frames: Optional[int] = None,
) -> Optional[dict]:
    """Create one pixel-aligned real-fake-real spliced video and return its metadata."""
    orig_frames, fps = _read_all_frames(orig_path)
    fake_frames, _ = _read_all_frames(fake_path)
    n = min(len(orig_frames), len(fake_frames))
    if n < 180 or orig_frames[0].shape != fake_frames[0].shape:
        return None
    orig_frames = orig_frames[:n]
    fake_frames = fake_frames[:n]

    # Optional symmetric extension ONLY for Preset Case 2 (~20s) if source clip < 540 frames
    if min_target_frames is not None and n < min_target_frames:
        pad_needed = min_target_frames - n
        # Prepend reversed prefix of real frames (smooth motion continuity, no cut)
        prefix_len = min(pad_needed // 2, n - 2)
        suffix_len = min(pad_needed - prefix_len, n - 2)
        pre = orig_frames[1 : prefix_len + 1][::-1]
        suf = orig_frames[-(suffix_len + 1) : -1][::-1]
        orig_seq = pre + orig_frames + suf
        fake_seq = pre + fake_frames + suf
        total = len(orig_seq)
    else:
        orig_seq = orig_frames
        fake_seq = fake_frames
        total = n

    margin = max(int(round(1.5 * fps)), 35)
    min_seg = max(int(round(2.5 * fps)), 65)
    max_seg = min(int(round(5.5 * fps)), total - 2 * margin)
    if max_seg <= min_seg:
        seg_len = max(total - 2 * margin, min_seg // 2)
    else:
        seg_len = int(rng.integers(min_seg, max_seg + 1))

    s = int(rng.integers(margin, max(margin + 1, total - margin - seg_len + 1)))
    e = min(total - margin, s + seg_len - 1)
    weights = _cosine_weights(total, s, e, fade=5)

    out_frames: list[np.ndarray] = []
    for idx in range(total):
        w = float(weights[idx])
        if w <= 0.0:
            out_frames.append(orig_seq[idx])
        elif w >= 1.0:
            out_frames.append(fake_seq[idx])
        else:
            blended = cv2.addWeighted(orig_seq[idx], 1.0 - w, fake_seq[idx], w, 0.0)
            out_frames.append(blended)

    _write_h264(out_frames, out_path, fps=fps)

    # Frame ground truth: frames with weight >= 0.5
    gt_mask = (weights >= 0.5).astype(np.uint8)
    gt_indices = np.where(gt_mask > 0)[0]
    s_gt, e_gt = int(gt_indices[0]), int(gt_indices[-1])
    id_info = parse_ffpp_identity(method, clip_stem)
    return {
        "video_id": out_path.stem,
        "video_path": str(out_path),
        "method": method,
        "clip_stem": clip_stem,
        "base_video_id": id_info["base_video_id"],
        "target_portrait_actor": id_info["target_portrait_actor"],
        "forgery_type": id_info["forgery_type"],
        "fps": round(fps, 3),
        "total_frames": int(total),
        "duration_sec": round(total / fps, 3),
        "start_frame": s_gt,
        "end_frame": e_gt,
        "t_start": round(s_gt / fps, 3),
        "t_end": round(e_gt / fps, 3),
    }


def generate_spliced_datasets(ffpp_root: Path, out_root: Path, seed: int = 2026) -> dict:
    """Generate 70 val + 140 test pixel-spliced videos + 1 ~20s Preset Case 2 demo video."""
    manifest_path = out_root / "spliced_manifest.json"
    if manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if len(data.get("val", [])) >= 60 and len(data.get("test", [])) >= 120 and data.get("preset_case2"):
            print("[splicing] Existing spliced_manifest.json verified, skipping.", flush=True)
            return data

    rng = np.random.default_rng(seed)
    clip_split = get_ffpp_clip_split_map()

    # Collect available pairs by split and method
    candidates = {"val": [], "test": []}
    for method in METHODS:
        vid_dir = ffpp_root / "manipulated_sequences" / method / "c23" / "videos"
        for p in sorted(vid_dir.glob("*.mp4")):
            sp = clip_split.get(p.stem)
            if sp in ("val", "test"):
                orig = ffpp_root / "original_sequences" / "youtube" / "c23" / "videos" / f"{p.stem.split('_')[0]}.mp4"
                if orig.is_file():
                    candidates[sp].append((method, p.stem, orig, p))

    # Deterministic balanced selection: 70 val, 140 test
    rng.shuffle(candidates["val"])
    rng.shuffle(candidates["test"])

    def _select_balanced(pool: list, target_n: int) -> list:
        by_m = {m: [x for x in pool if x[0] == m] for m in METHODS}
        chosen = []
        idx = 0
        while len(chosen) < target_n:
            added = False
            for m in METHODS:
                if idx < len(by_m[m]) and len(chosen) < target_n:
                    chosen.append(by_m[m][idx])
                    added = True
            if not added:
                break
            idx += 1
        return chosen

    val_sel = _select_balanced(candidates["val"], 70)
    test_sel = _select_balanced(candidates["test"], 140)

    out_records = {"val": [], "test": [], "preset_case2": None}
    for sp, items in (("val", val_sel), ("test", test_sel)):
        for method, stem, orig, fake in items:
            out_mp4 = out_root / sp / f"spliced_{method}_{stem}.mp4"
            rec = build_spliced_clip(orig, fake, out_mp4, method, stem, rng)
            if rec is not None:
                rec["split"] = sp
                out_records[sp].append(rec)
        print(f"[splicing] Built {len(out_records[sp])} spliced clips for {sp}", flush=True)

    # Preset Case 2: ~20s (600 frames) high-resolution Deepfakes/FaceSwap test clip
    best_demo = None
    best_len = 0
    for method, stem, orig, fake in candidates["test"]:
        if method not in ("Deepfakes", "FaceSwap"):
            continue
        cap = cv2.VideoCapture(str(orig))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if w >= 1000 and n > best_len:
            best_len = n
            best_demo = (method, stem, orig, fake)
    if best_demo is None and candidates["test"]:
        best_demo = candidates["test"][0]

    if best_demo is not None:
        m, st, orig, fake = best_demo
        preset_mp4 = out_root / "preset_case2_spliced_20s.mp4"
        rec = build_spliced_clip(orig, fake, preset_mp4, m, st, rng, min_target_frames=600)
        if rec is not None:
            rec["orig_source"] = str(orig)
            out_records["preset_case2"] = rec
            print(f"[splicing] Preset Case 2 ready: {rec['duration_sec']}s ({rec['t_start']}s - {rec['t_end']}s)", flush=True)

    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(out_records, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_records
