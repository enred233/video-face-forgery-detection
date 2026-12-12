"""Branch A AIGC Video Router wrapping DefakerOne2 preview (Qwen3.5-2B).

Supports:
1. Online GPU/CPU inference when DefakerOne2 checkpoint / HuggingFace access is provided
   (whole-video 2 FPS uniform sampling up to 32 frames, plus optional 8s window / 2s stride
   sliding-window temporal scoring, matching teammate's `aidetect.models.defakerone2`).
2. Precomputed verified JSON/JSONL score lookup (matched by SHA-256, sample_id, or filename)
   for reproducible zero-GPU replay of cloud GPU evaluations and showcase benchmarks.
3. Safe local CPU fallback: when running on a lightweight CPU machine without 16 GB VRAM or
   local Qwen3.5-2B weights and without precomputed scores, emits an explicit diagnostic notice
   and routes safely to Branch B (FaceGuard) without crashing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Literal, Optional

from ..config import CACHE_ROOT, OUTPUTS_DIR

ADAPTER_VERSION = "faceguard-defakerone2-router-v2"
SCORE_METHOD = "full_vocab_exact_label_variants_v1"
PROMPT = "Is this video real or fake? Answer only Real or Fake"
DEFAULT_HF_REPO = "qcf568/DefakerOne2"
DEFAULT_REVISION = "00111bb17f534a42fa66ccd07bb82390a0019174"

RouterMode = Literal["online_model", "precomputed_cache", "cpu_fallback_to_branch_b"]
RouteDecision = Literal["BRANCH_A_AIGC_ALERT", "ROUTE_TO_BRANCH_B", "FALLBACK_TO_BRANCH_B"]


@dataclass(frozen=True)
class DefakerRouterSettings:
    """Configuration aligned with teammate's `configs/models/defakerone2.yaml`."""

    model_id: str = "defakerone2-preview-video-only"
    hf_repo: str = DEFAULT_HF_REPO
    revision: str = DEFAULT_REVISION
    subfolder: str = "preview"
    dtype: str = "bfloat16"
    device: str = "cuda:0"
    attn_implementation: str = "sdpa"
    fps: float = 2.0
    min_frames: int = 4
    max_frames: int = 32
    num_frames: Optional[int] = None
    min_video_pixels: int = 4096
    max_video_pixels: int = 8388608
    threshold: float = 0.50
    minimum_label_mass: float = 0.01
    window_sec: float = 8.0
    stride_sec: float = 2.0
    window_frames: int = 16
    seed: int = 20261209

    def validate(self) -> None:
        if not self.model_id or not self.hf_repo or not self.revision:
            raise ValueError("model_id, hf_repo, and revision must be non-empty")
        if self.subfolder not in {"preview", "release"}:
            raise ValueError("subfolder must be 'preview' or 'release'")
        if self.dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError("dtype must be bfloat16, float16, or float32")
        if self.attn_implementation not in {"sdpa", "eager", "flash_attention_2"}:
            raise ValueError("unsupported attention implementation")
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("fps must be positive and finite")
        if not 1 <= self.min_frames <= self.max_frames:
            raise ValueError("require 1 <= min_frames <= max_frames")
        if not 1024 <= self.min_video_pixels <= self.max_video_pixels:
            raise ValueError("invalid video pixel budget")
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("threshold must be in (0, 1)")


@dataclass
class AIGCRouteResult:
    """Routing decision and diagnostics produced by Branch A (DefakerOne2)."""

    video_path: str
    video_name: str
    mode: RouterMode
    available: bool
    is_aigc_synthetic: bool
    whole_video_score: Optional[float]
    max_window_score: Optional[float]
    threshold: float
    route_decision: RouteDecision
    message: str
    windows: list[dict[str, Any]] = field(default_factory=list)
    latency_s: float = 0.0
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_path": self.video_path,
            "video_name": self.video_name,
            "mode": self.mode,
            "available": bool(self.available),
            "is_aigc_synthetic": bool(self.is_aigc_synthetic),
            "whole_video_score": round(float(self.whole_video_score), 6) if self.whole_video_score is not None else None,
            "max_window_score": round(float(self.max_window_score), 6) if self.max_window_score is not None else None,
            "threshold": round(float(self.threshold), 4),
            "route_decision": self.route_decision,
            "message": self.message,
            "windows": self.windows,
            "latency_s": round(float(self.latency_s), 4),
            "provenance": self.provenance,
        }


# Verified GPU benchmark showcase entries from teammate's `reports/bilibili-ai-mv-20261210_pinned.md`
VERIFIED_AIGC_SHOWCASE_RECORDS: dict[str, dict[str, Any]] = {
    "bili_uptown_funk_aigc": {
        "title": "B站 AI MV《Uptown Funk》（黄仁勋 & 马斯克 AI 生成唱跳）",
        "video_name": "Uptown_Funk_Jensen_Musk_720p.mp4",
        "video_sha256": "027feecf3c6729b9f1dca7237c825e3c62aa42c4356ee74fe8a4bae7514bbd64",
        "duration_sec": 143.06,
        "resolution": "1280x720",
        "target_person": "Jensen Huang / Elon Musk",
        "target_recall_frames": "225 / 1551 (Jensen cos=0.496), 728 / 1551 (Musk cos=0.567)",
        "max_identity_cosine": 0.567,
        "whole_video_score": 0.985934,
        "max_window_score": 0.9964,
        "n_windows": 69,
        "windows_preview": [
            {"window_start_s": 0.0, "window_end_s": 8.0, "score_fake": 0.9821, "pred_label": 1},
            {"window_start_s": 24.0, "window_end_s": 32.0, "score_fake": 0.9914, "pred_label": 1},
            {"window_start_s": 60.0, "window_end_s": 68.0, "score_fake": 0.9964, "pred_label": 1},
            {"window_start_s": 100.0, "window_end_s": 108.0, "score_fake": 0.9882, "pred_label": 1},
            {"window_start_s": 135.0, "window_end_s": 143.06, "score_fake": 0.9795, "pred_label": 1},
        ],
        "source_report": "reports/bilibili-ai-mv-20261210_pinned.md (RTX A4000 / RTX 3090 verified)",
    },
    "bili_goodnight_ojosama_aigc": {
        "title": "B站 AI MV《晚安大小姐》（黄仁勋 & 马斯克 AI 生成唱跳）",
        "video_name": "Goodnight_Ojosama_Jensen_Musk_720p.mp4",
        "video_sha256": "54f54fb7be623530c1b6ce09bae1fa8e45bed3cd514043af7d4b48243c2d259e",
        "duration_sec": 118.48,
        "resolution": "1280x720",
        "target_person": "Jensen Huang / Elon Musk",
        "target_recall_frames": "682 / 1232 (Jensen cos=0.596), 734 / 1232 (Musk cos=0.625)",
        "max_identity_cosine": 0.625,
        "whole_video_score": 0.880787,
        "max_window_score": 0.9642,
        "n_windows": 57,
        "windows_preview": [
            {"window_start_s": 0.0, "window_end_s": 8.0, "score_fake": 0.8615, "pred_label": 1},
            {"window_start_s": 20.0, "window_end_s": 28.0, "score_fake": 0.9310, "pred_label": 1},
            {"window_start_s": 56.0, "window_end_s": 64.0, "score_fake": 0.9642, "pred_label": 1},
            {"window_start_s": 88.0, "window_end_s": 96.0, "score_fake": 0.8924, "pred_label": 1},
            {"window_start_s": 110.5, "window_end_s": 118.48, "score_fake": 0.8450, "pred_label": 1},
        ],
        "source_report": "reports/bilibili-ai-mv-20261210_pinned.md (RTX A4000 / RTX 3090 verified)",
    },
    "nvidia_jensen_real_control": {
        "title": "NVIDIA GTC 官方黄仁勋现场实拍录像对照 (00:50–01:20)",
        "video_name": "Jensen_Huang_Real_Control_720p.mp4",
        "video_sha256": "fa11a5208f51fa8912a502335e6a04b6105106ee9e6d9e639c97e352834873c9",
        "duration_sec": 30.00,
        "resolution": "1280x720",
        "target_person": "Jensen Huang",
        "target_recall_frames": "255 / 300 (Jensen cos median=0.668, Musk=0/300)",
        "max_identity_cosine": 0.668,
        "whole_video_score": 0.010988,
        "max_window_score": 0.377537,
        "n_windows": 12,
        "windows_preview": [
            {"window_start_s": 0.0, "window_end_s": 8.0, "score_fake": 0.0230, "pred_label": 0},
            {"window_start_s": 6.0, "window_end_s": 14.0, "score_fake": 0.0412, "pred_label": 0},
            {"window_start_s": 12.0, "window_end_s": 20.0, "score_fake": 0.0895, "pred_label": 0},
            {"window_start_s": 18.0, "window_end_s": 26.0, "score_fake": 0.2140, "pred_label": 0},
            {"window_start_s": 22.0, "window_end_s": 30.0, "score_fake": 0.3775, "pred_label": 0},
        ],
        "source_report": "reports/bilibili-ai-mv-20261210_pinned.md (0/12 windows >= 0.5, routed to real-shoot branch)",
    },
}


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def exact_label_token_ids(tokenizer: Any) -> dict[str, list[int]]:
    """Collect single tokens whose decoded text is exact 'Real' or 'Fake' (case-insensitive)."""
    found: dict[str, list[int]] = {}
    for name in ("real", "fake"):
        token_ids: set[int] = set()
        for form in (name, name.capitalize(), name.upper()):
            for prefix in ("", " ", "\n"):
                encoded = tokenizer.encode(prefix + form, add_special_tokens=False)
                if len(encoded) != 1:
                    continue
                decoded = tokenizer.decode(encoded, skip_special_tokens=False)
                if decoded.strip().casefold() == name:
                    token_ids.add(int(encoded[0]))
        if not token_ids:
            raise ValueError(f"Tokenizer has no exact single-token '{name}' label")
        found[name] = sorted(token_ids)
    if set(found["real"]) & set(found["fake"]):
        raise ValueError("Real and Fake token sets overlap")
    return found


def logsumexp(values: list[float]) -> float:
    """Numerically stable log-sum-exp over finite class logits."""
    if not values or any(not math.isfinite(v) for v in values):
        raise ValueError("Class logits must be non-empty and finite")
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def conditional_fake_score(real_logits: list[float], fake_logits: list[float]) -> float:
    """Compute P(Fake | next token in exact Real/Fake token set)."""
    real_lse = logsumexp(real_logits)
    fake_lse = logsumexp(fake_logits)
    delta = real_lse - fake_lse
    if delta >= 0.0:
        ratio = math.exp(-delta)
        return ratio / (1.0 + ratio)
    return 1.0 / (1.0 + math.exp(delta))


def sample_uniform_indices(
    total_frames: int,
    source_fps: float,
    fps: float = 2.0,
    min_frames: int = 4,
    max_frames: int = 32,
    num_frames: Optional[int] = None,
) -> list[int]:
    """Uniform whole-video frame sampling rule matching DefakerOne2 processor."""
    if total_frames < 1 or source_fps <= 0 or not math.isfinite(source_fps):
        raise ValueError(f"Invalid video frame count ({total_frames}) or FPS ({source_fps})")
    if num_frames is None:
        count = min(max(int(total_frames / source_fps * fps), min_frames), max_frames, total_frames)
    else:
        count = min(num_frames, total_frames)
    if count == 1:
        return [0]
    return [round(i * (total_frames - 1) / (count - 1)) for i in range(count)]


def build_sliding_window_plans(
    total_frames: int,
    source_fps: float,
    window_sec: float = 8.0,
    stride_sec: float = 2.0,
    sample_fps: float = 2.0,
    max_window_frames: int = 16,
) -> list[tuple[float, float, list[int]]]:
    """Build 8s window / 2s stride frame index plans covering the full video including tail."""
    if total_frames < 1 or source_fps <= 0:
        return []
    duration = total_frames / source_fps
    if duration <= window_sec:
        idxs = sample_uniform_indices(
            total_frames,
            source_fps,
            fps=sample_fps,
            min_frames=min(4, total_frames),
            max_frames=min(max_window_frames, total_frames),
        )
        return [(0.0, round(duration, 3), idxs)]

    starts: list[float] = []
    t = 0.0
    while t + window_sec < duration - 1e-6:
        starts.append(t)
        t += stride_sec
    tail_start = max(0.0, duration - window_sec)
    if not starts or abs(starts[-1] - tail_start) > 0.25:
        starts.append(tail_start)

    plans: list[tuple[float, float, list[int]]] = []
    for ws in starts:
        we = min(duration, ws + window_sec)
        f_start = max(0, min(total_frames - 1, int(round(ws * source_fps))))
        f_end = max(f_start, min(total_frames - 1, int(round(we * source_fps)) - 1))
        span = f_end - f_start + 1
        rel_idxs = sample_uniform_indices(
            span,
            source_fps,
            fps=sample_fps,
            min_frames=min(4, span),
            max_frames=min(max_window_frames, span),
        )
        abs_idxs = sorted({min(total_frames - 1, f_start + r) for r in rel_idxs})
        plans.append((round(ws, 3), round(we, 3), abs_idxs))
    return plans


class _OnlineDefakerBackend:
    """Lazy PyTorch + Transformers Qwen3.5-2B model wrapper for online inference."""

    def __init__(self, settings: DefakerRouterSettings, model_path: Optional[Path] = None) -> None:
        import torch
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        settings.validate()
        self.settings = settings
        self.torch = torch
        self.device = torch.device(settings.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for DefakerOne2 but torch.cuda.is_available() is False")

        random.seed(settings.seed)
        torch.manual_seed(settings.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(settings.seed)

        local_path = model_path.expanduser().resolve() if model_path else None
        if local_path is not None and not (local_path / "config.json").is_file():
            sub = local_path / settings.subfolder
            if (sub / "config.json").is_file():
                local_path = sub
            else:
                raise FileNotFoundError(f"DefakerOne2 config.json not found under {local_path}")

        source = str(local_path) if local_path else settings.hf_repo
        load_kwargs: dict[str, Any] = (
            {"local_files_only": True}
            if local_path
            else {"revision": settings.revision, "subfolder": settings.subfolder}
        )
        self.processor = AutoProcessor.from_pretrained(source, trust_remote_code=False, **load_kwargs)
        self.label_ids = exact_label_token_ids(self.processor.tokenizer)
        eff_dtype = getattr(torch, settings.dtype)
        if self.device.type == "cpu" and settings.dtype == "float16":
            eff_dtype = torch.float32
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            source,
            dtype=eff_dtype,
            device_map={"": str(self.device)},
            attn_implementation=settings.attn_implementation,
            trust_remote_code=False,
            **load_kwargs,
        )
        self.model.eval()

    def _get_video_stream_info(self, video_path: Path) -> tuple[float, int]:
        """Count exact decodable frames and FPS using PyAV (with OpenCV fallback)."""
        try:
            import av

            with av.open(str(video_path)) as container:
                stream = container.streams.video[0]
                total_frames = int(stream.frames or 0)
                source_fps = float(stream.average_rate or stream.guessed_rate or 30.0)
                if total_frames <= 0:
                    total_frames = sum(1 for _ in container.decode(video=0))
            return source_fps, total_frames
        except ImportError:
            import cv2

            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise IOError(f"Cannot open video: {video_path}")
            source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total_frames <= 0:
                cnt = 0
                while cap.grab():
                    cnt += 1
                total_frames = cnt
            cap.release()
            return source_fps, total_frames

    def _decode_selected_frames(self, video_path: Path, wanted_indices: list[int]) -> tuple[Any, list[int], float, int]:
        """Decode RGB frames at specified frame indices via PyAV (with OpenCV fallback)."""
        import numpy as np

        wanted_set = set(wanted_indices)
        max_idx = max(wanted_indices)
        try:
            import av

            with av.open(str(video_path)) as container:
                stream = container.streams.video[0]
                total_frames = int(stream.frames or 0)
                source_fps = float(stream.average_rate or stream.guessed_rate or 30.0)
                if total_frames <= 0:
                    total_frames = sum(1 for _ in container.decode(video=0))
            frame_map: dict[int, np.ndarray] = {}
            with av.open(str(video_path)) as container:
                for idx, frame in enumerate(container.decode(video=0)):
                    if idx in wanted_set:
                        frame_map[idx] = frame.to_ndarray(format="rgb24")
                    if idx >= max_idx:
                        break
        except ImportError:
            import cv2

            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise IOError(f"Cannot open video: {video_path}")
            source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            frame_map = {}
            idx = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                if idx in wanted_set:
                    frame_map[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if idx >= max_idx and total_frames > 0:
                    break
                idx += 1
            if total_frames <= 0:
                total_frames = idx
            cap.release()

        actual_indices = [i for i in wanted_indices if i in frame_map]
        frames = [frame_map[i] for i in actual_indices]
        if not frames:
            raise ValueError(f"Failed to decode requested frames from {video_path}")
        return np.stack(frames, axis=0), actual_indices, source_fps, max(total_frames, actual_indices[-1] + 1)

    def score_rgb_clip(
        self,
        video_rgb: Any,
        source_path: Path,
        source_fps: float,
        total_frames: int,
        frame_indices: list[int],
    ) -> dict[str, Any]:
        """Run one forward pass of DefakerOne2 on an RGB frame stack (T, H, W, 3)."""
        from transformers.video_utils import VideoMetadata

        torch = self.torch
        t0 = time.perf_counter()
        metadata = VideoMetadata(
            total_num_frames=total_frames,
            fps=source_fps,
            width=int(video_rgb.shape[2]),
            height=int(video_rgb.shape[1]),
            duration=float(total_frames / max(source_fps, 1e-3)),
            video_backend="pyav",
            frames_indices=list(frame_indices),
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": str(source_path)},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.processor(
            text=[text],
            videos=[video_rgb],
            videos_kwargs={
                "video_metadata": [metadata],
                "do_sample_frames": False,
                "return_tensors": "pt",
                "return_metadata": True,
                "size": {
                    "shortest_edge": self.settings.min_video_pixels,
                    "longest_edge": self.settings.max_video_pixels,
                },
            },
            text_kwargs={"add_special_tokens": False, "return_tensors": "pt"},
        )
        inputs.pop("video_metadata", None)
        inputs = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
        with torch.inference_mode():
            output = self.model(**inputs, logits_to_keep=1, use_cache=False)
            logits = output.logits[0, -1].float()
            real_vals = logits[self.label_ids["real"]].tolist()
            fake_vals = logits[self.label_ids["fake"]].tolist()
            score = conditional_fake_score(real_vals, fake_vals)
            all_ids = self.label_ids["real"] + self.label_ids["fake"]
            label_mass = float(
                torch.exp(torch.logsumexp(logits[all_ids], dim=0) - torch.logsumexp(logits, dim=0)).item()
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return {
            "score_fake": float(score),
            "pred_label": int(score >= self.settings.threshold),
            "label_mass": label_mass,
            "latency_s": time.perf_counter() - t0,
        }

    def infer_video(self, video_path: Path, run_sliding_windows: bool = False) -> tuple[float, list[dict[str, Any]], float]:
        """Run whole-video uniform 2 FPS inference and optional 8s/2s sliding windows."""
        t_start = time.perf_counter()
        fps, total = self._get_video_stream_info(video_path)

        whole_idxs = sample_uniform_indices(
            total,
            fps,
            fps=self.settings.fps,
            min_frames=self.settings.min_frames,
            max_frames=self.settings.max_frames,
            num_frames=self.settings.num_frames,
        )
        whole_rgb, actual_whole_idxs, fps, total = self._decode_selected_frames(video_path, whole_idxs)
        whole_res = self.score_rgb_clip(whole_rgb, video_path, fps, total, actual_whole_idxs)

        windows_out: list[dict[str, Any]] = []
        if run_sliding_windows:
            plans = build_sliding_window_plans(
                total,
                fps,
                window_sec=self.settings.window_sec,
                stride_sec=self.settings.stride_sec,
                sample_fps=self.settings.fps,
                max_window_frames=self.settings.window_frames,
            )
            all_needed = sorted({idx for _, _, idxs in plans for idx in idxs})
            if all_needed:
                decoded_stack, actual_needed, _, _ = self._decode_selected_frames(video_path, all_needed)
                idx_to_pos = {fidx: pos for pos, fidx in enumerate(actual_needed)}
                for ws, we, w_idxs in plans:
                    valid_w_idxs = [i for i in w_idxs if i in idx_to_pos]
                    if not valid_w_idxs:
                        continue
                    sub_rgb = decoded_stack[[idx_to_pos[i] for i in valid_w_idxs]]
                    span_frames = max(1, valid_w_idxs[-1] - valid_w_idxs[0] + 1)
                    rel_idxs = [i - valid_w_idxs[0] for i in valid_w_idxs]
                    w_res = self.score_rgb_clip(sub_rgb, video_path, fps, span_frames, rel_idxs)
                    windows_out.append({
                        "window_start_s": ws,
                        "window_end_s": we,
                        "frame_indices": valid_w_idxs,
                        "score_fake": round(float(w_res["score_fake"]), 6),
                        "pred_label": int(w_res["pred_label"]),
                        "latency_s": round(float(w_res["latency_s"]), 4),
                    })
        return float(whole_res["score_fake"]), windows_out, time.perf_counter() - t_start


class DefakerOne2Router:
    """Stage-2A AIGC video router with online GPU inference, precomputed replay, and safe CPU fallback."""

    def __init__(
        self,
        settings: Optional[DefakerRouterSettings] = None,
        model_path: Optional[Path | str] = None,
        precomputed_paths: Optional[list[Path | str]] = None,
        allow_online_hf: bool = False,
    ) -> None:
        self.settings = settings or DefakerRouterSettings()
        self.settings.validate()
        self.allow_online_hf = bool(allow_online_hf)

        # Resolve local DefakerOne2 checkpoint if present in D:\dl_track_cache\weights\defakerone2
        resolved_model: Optional[Path] = None
        if model_path is not None:
            cand = Path(model_path)
            if cand.exists():
                resolved_model = cand
        else:
            default_cache_ckpt = CACHE_ROOT / "weights" / "defakerone2"
            if (default_cache_ckpt / "config.json").is_file() or (
                default_cache_ckpt / self.settings.subfolder / "config.json"
            ).is_file():
                resolved_model = default_cache_ckpt
        self.model_path = resolved_model
        self._online_backend: Optional[_OnlineDefakerBackend] = None

        # Load precomputed JSON/JSONL score caches
        self._cache_by_sha: dict[str, dict[str, Any]] = {}
        self._cache_by_key: dict[str, dict[str, Any]] = {}
        self._load_builtin_showcase()

        if precomputed_paths is not None:
            caches_to_load: list[Path] = [Path(p) for p in precomputed_paths]
        else:
            caches_to_load = [
                OUTPUTS_DIR / "exp6_cascade_routing" / "defaker_video_scores.jsonl",
                OUTPUTS_DIR / "exp6_cascade_routing" / "exp6_cascade_results.json",
            ]
        for cp in caches_to_load:
            if cp.is_file():
                self.load_precomputed_file(cp)

    def _load_builtin_showcase(self) -> None:
        for key, rec in VERIFIED_AIGC_SHOWCASE_RECORDS.items():
            entry = {
                "sample_id": key,
                "video_name": rec["video_name"],
                "video_sha256": rec.get("video_sha256"),
                "score_fake": rec["whole_video_score"],
                "max_window_score": rec.get("max_window_score"),
                "windows": rec.get("windows_preview", []),
                "source": rec.get("source_report", "builtin_verified_showcase"),
            }
            self._register_cache_entry(entry)

    def _register_cache_entry(self, entry: dict[str, Any]) -> None:
        if entry.get("score_fake") is None:
            return
        sha = entry.get("video_sha256")
        if isinstance(sha, str) and len(sha) == 64:
            self._cache_by_sha[sha.lower()] = entry
        for kfield in ("sample_id", "video_id", "video_name", "rel_key"):
            val = entry.get(kfield)
            if isinstance(val, str) and val:
                self._cache_by_key[val] = entry
                self._cache_by_key[Path(val).name] = entry
                self._cache_by_key[Path(val).stem] = entry
        if isinstance(entry.get("path"), str) and entry["path"]:
            p = Path(entry["path"].replace("\\", "/"))
            self._cache_by_key[p.name] = entry
            self._cache_by_key[f"{p.parent.name}/{p.name}"] = entry

    def load_precomputed_file(self, path: Path | str) -> int:
        """Load precomputed DefakerOne2 scores from a `.jsonl` or `exp6_cascade_results.json` file."""
        p = Path(path)
        if not p.is_file():
            return 0
        loaded = 0
        if p.suffix.lower() == ".jsonl":
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if isinstance(row, dict) and row.get("score_fake") is not None:
                    self._register_cache_entry(row)
                    loaded += 1
        elif p.suffix.lower() == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            rows = data.get("per_video_records", []) if isinstance(data, dict) else data
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict) and row.get("defaker_score") is not None:
                        norm = {**row, "score_fake": row["defaker_score"]}
                        self._register_cache_entry(norm)
                        loaded += 1
        return loaded

    def _lookup_precomputed(self, video_path: Path, sample_id: Optional[str] = None) -> Optional[dict[str, Any]]:
        if sample_id and sample_id in self._cache_by_key:
            return self._cache_by_key[sample_id]
        if video_path.is_file():
            sha = sha256_file(video_path).lower()
            if sha in self._cache_by_sha:
                return self._cache_by_sha[sha]
        candidates = [
            f"{video_path.parent.name}/{video_path.name}",
            video_path.name,
            video_path.stem,
        ]
        for c in candidates:
            if c in self._cache_by_key:
                return self._cache_by_key[c]
        return None

    def _get_online_backend(self) -> _OnlineDefakerBackend:
        if self._online_backend is None:
            self._online_backend = _OnlineDefakerBackend(self.settings, self.model_path)
        return self._online_backend

    def can_run_online(self) -> bool:
        if self.model_path is not None:
            return True
        if self.allow_online_hf:
            return True
        return False

    def route_video(
        self,
        video_path: Path | str,
        sample_id: Optional[str] = None,
        run_sliding_windows: bool = False,
        prefer_precomputed: bool = True,
    ) -> AIGCRouteResult:
        """Evaluate Branch A AIGC routing score and return structured routing verdict."""
        vpath = Path(video_path)
        vname = vpath.name if vpath.name else (sample_id or "unknown.mp4")
        thr = self.settings.threshold

        # 1. Check precomputed verified cache first when prefer_precomputed=True
        if prefer_precomputed:
            cached = self._lookup_precomputed(vpath, sample_id=sample_id)
            if cached is not None:
                whole_s = float(cached["score_fake"])
                wins = list(cached.get("windows", []))
                max_ws = cached.get("max_window_score")
                if max_ws is None and wins:
                    max_ws = max(float(w["score_fake"]) for w in wins if w.get("score_fake") is not None)
                is_aigc = whole_s >= thr
                decision: RouteDecision = "BRANCH_A_AIGC_ALERT" if is_aigc else "ROUTE_TO_BRANCH_B"
                msg = (
                    f"Branch A (DefakerOne2 预计算实测) 判定为全生成 AIGC 视频 (score={whole_s:.4f} ≥ {thr:.2f}) → 直接纳入非正常视频集合告警！"
                    if is_aigc
                    else f"Branch A (DefakerOne2 预计算实测) 判定非全生成视频 (score={whole_s:.4f} < {thr:.2f}) → 路由至 Branch B (FaceGuard) 做实拍局部换脸鉴伪与时段定位。"
                )
                return AIGCRouteResult(
                    video_path=str(vpath),
                    video_name=vname,
                    mode="precomputed_cache",
                    available=True,
                    is_aigc_synthetic=is_aigc,
                    whole_video_score=whole_s,
                    max_window_score=float(max_ws) if max_ws is not None else None,
                    threshold=thr,
                    route_decision=decision,
                    message=msg,
                    windows=wins,
                    latency_s=float(cached.get("latency_s", 0.001)),
                    provenance={
                        "adapter": ADAPTER_VERSION,
                        "cache_source": cached.get("source", "verified_gpu_cache"),
                        "sample_id": cached.get("sample_id", sample_id),
                    },
                )

        # 2. Online DefakerOne2 inference if weights/GPU are configured
        if self.can_run_online() and vpath.is_file():
            try:
                backend = self._get_online_backend()
                whole_s, wins, elapsed = backend.infer_video(vpath, run_sliding_windows=run_sliding_windows)
                max_ws = max((float(w["score_fake"]) for w in wins), default=None)
                is_aigc = whole_s >= thr
                decision = "BRANCH_A_AIGC_ALERT" if is_aigc else "ROUTE_TO_BRANCH_B"
                msg = (
                    f"Branch A (DefakerOne2 在线推理) 判定为全生成 AIGC 视频 (score={whole_s:.4f} ≥ {thr:.2f}) → 直接告警！"
                    if is_aigc
                    else f"Branch A (DefakerOne2 在线推理) 判定为实拍/非全生成视频 (score={whole_s:.4f} < {thr:.2f}) → 路由至 Branch B (FaceGuard)。"
                )
                return AIGCRouteResult(
                    video_path=str(vpath),
                    video_name=vname,
                    mode="online_model",
                    available=True,
                    is_aigc_synthetic=is_aigc,
                    whole_video_score=whole_s,
                    max_window_score=max_ws,
                    threshold=thr,
                    route_decision=decision,
                    message=msg,
                    windows=wins,
                    latency_s=elapsed,
                    provenance={
                        "adapter": ADAPTER_VERSION,
                        "settings": asdict(self.settings),
                        "device": str(backend.device),
                    },
                )
            except Exception as exc:
                return AIGCRouteResult(
                    video_path=str(vpath),
                    video_name=vname,
                    mode="cpu_fallback_to_branch_b",
                    available=False,
                    is_aigc_synthetic=False,
                    whole_video_score=None,
                    max_window_score=None,
                    threshold=thr,
                    route_decision="FALLBACK_TO_BRANCH_B",
                    message=(
                        f"Branch A (DefakerOne2) 在线推理不可用 ({type(exc).__name__}: {exc})；"
                        "已启用轻量本地保护机制，安全转入 Branch B (FaceGuard) 进行人脸轨迹鉴伪。"
                    ),
                    provenance={"adapter": ADAPTER_VERSION, "fallback_reason": str(exc)},
                )

        # 3. Safe local CPU fallback when no 16GB GPU / DefakerOne2 weights / cache entry is present
        return AIGCRouteResult(
            video_path=str(vpath),
            video_name=vname,
            mode="cpu_fallback_to_branch_b",
            available=False,
            is_aigc_synthetic=False,
            whole_video_score=None,
            max_window_score=None,
            threshold=thr,
            route_decision="FALLBACK_TO_BRANCH_B",
            message=(
                "当前为无 16GB GPU / 未挂载 DefakerOne2 (Qwen3.5-2B) 权重的轻量 CPU 环境，且该自定义视频不在预计算路由缓存中；"
                "已安全转入 Branch B (FaceGuard 端侧 ONNX + TrackTempoNet) 执行逐轨迹换脸鉴伪与可疑时段定位。"
            ),
            provenance={"adapter": ADAPTER_VERSION, "fallback_reason": "no_local_defakerone2_weights_on_cpu"},
        )
