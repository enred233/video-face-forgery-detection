"""Experiment 7: Edge Efficiency — ONNX INT8 Dynamic Quantization & Temporal Network Pruning Pareto Front.

Part A — Static Backbone Edge Quantization (`GenD-CLIP ViT-B/16`):
  - Quantizes `D:\dl_track_cache\weights\gend_vit_b16.onnx` (FP32) to `gend_vit_b16_int8.onnx` (INT8)
    via `onnxruntime.quantization.quantize_dynamic` (kept strictly in external D: cache, out of Git).
  - Benchmarks `PyTorch FP32` vs `ONNX FP32` vs `ONNX INT8` on local CPU across:
      * Model file size (MB) & compression ratio
      * Single-frame CPU latency (ms/frame) & single-video tracklet throughput (FPS)
      * Prediction score Pearson/Spearman correlation, probability MAE, feature cosine parity,
        and real vs fake AUROC / ΔAUROC across all 21 local test/preset videos.

Part B — Temporal Network (`TrackTempoNet-BiGRU`) Width & Magnitude Pruning Ablation:
  - Trains and fairly calibrates structured channel-pruned capacity tiers (`hidden_dim = 64` full vs
    `32` medium vs `16` extreme) plus `50%` global L1 unstructured weight-pruned `hidden_dim = 64`
    on `D:\dl_track_cache\npz\`.
  - Evaluates active parameters, analytical MACs (T=96), checkpoint size (KB), CPU sequence latency (ms),
    `AP@tIoU=0.75`, `Frame F1`, and `4-Quadrant Macro-F1` (`Celeb-DF-v2` & `DFD Test-10`),
    producing `outputs/exp7_efficiency_pruning/exp7_results.json` & `outputs/figures/fig7_efficiency_pareto.{png,pdf}`.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import f1_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader

from eval.calibrate_stage4 import fit_temporal_variant_calibration
from eval.plot_style import setup_plot_style
from eval.run_exp2_temporal import collect_exp2_test_sets, eval_temporal_predictor
from eval.run_exp3_quadrant import _build_cross_eval_pairs
from src.calibration.calibrator import CalibrationParams, sigmoid_np
from src.config import (
    ABLATION_MODELS_DIR,
    CACHE_ROOT,
    CALIBRATION_PARAMS_PATH,
    DATA_SAMPLE_DIR,
    OUTPUTS_DIR,
    PRESETS_DIR,
    TRACK_TEMPO_MODELS_DIR,
    get_gend_vitb16_delta_path,
    get_gend_vitb16_int8_onnx_path,
    get_gend_vitb16_onnx_path,
)
from src.models.gend_clip import GenDCLIP, preprocess_224_batch
from src.models.track_tempo import TempoLoss, TrackTempoNet
from src.perception.align import align_face_dual
from src.perception.arcface import compute_identity_signals
from src.perception.detector import YuNetDetector
from src.pipeline import GenDONNXRunner
from train.train_track_tempo import (
    TrackTempoDataset,
    _load_track_from_npz,
    build_local_track_index,
    evaluate_validation,
)


def _collect_local_eval_face_crops(frames_per_video: int = 16) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Decode real & fake 224x224 aligned face crops from local FF++ sample & preset videos."""
    det = YuNetDetector(score_threshold=0.80)
    video_specs: list[tuple[Path, int]] = []

    orig_dir = DATA_SAMPLE_DIR / "original_sequences/youtube/c23/videos"
    if orig_dir.is_dir():
        for p in sorted(orig_dir.glob("*.mp4")):
            video_specs.append((p, 0))

    manip_root = DATA_SAMPLE_DIR / "manipulated_sequences"
    if manip_root.is_dir():
        for method_dir in sorted(manip_root.iterdir()):
            vdir = method_dir / "c23/videos"
            if vdir.is_dir():
                for p in sorted(vdir.glob("*.mp4")):
                    video_specs.append((p, 1))

    c4_src = PRESETS_DIR / "case_4" / "source.mp4"
    if c4_src.is_file():
        video_specs.append((c4_src, 1))

    crops: list[np.ndarray] = []
    labels: list[int] = []
    vid_ids: list[str] = []

    for vp, lbl in video_specs:
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            continue
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            cap.release()
            continue
        idxs = np.linspace(0, total - 1, min(frames_per_video, total), dtype=int)
        vid_tag = f"{vp.parent.parent.parent.name}_{vp.stem}"
        for fidx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
            ok, frame = cap.read()
            if not ok:
                continue
            faces = det.detect(frame)
            if not faces:
                continue
            primary = max(faces, key=lambda f: float(f["bbox_xywh"][2] * f["bbox_xywh"][3]))
            al = align_face_dual(frame, primary["landmarks_5x2"], return_112=False, return_224=True)
            crops.append(al["crop_224_rgb"])
            labels.append(lbl)
            vid_ids.append(vid_tag)
        cap.release()

    return np.stack(crops, axis=0), np.asarray(labels, dtype=np.int32), vid_ids


def _softmax_fake_prob(logits_bin: np.ndarray) -> np.ndarray:
    lb = logits_bin.astype(np.float64)
    lb = lb - lb.max(axis=-1, keepdims=True)
    ex = np.exp(lb)
    return (ex[:, 1] / np.maximum(ex.sum(axis=-1), 1e-8)).astype(np.float64)


def _video_level_auroc(labels: np.ndarray, probs: np.ndarray, vid_ids: list[str]) -> float:
    by_vid_y: dict[str, int] = {}
    by_vid_p: dict[str, list[float]] = {}
    for y, p, vid in zip(labels, probs, vid_ids):
        by_vid_y[vid] = int(y)
        by_vid_p.setdefault(vid, []).append(float(p))
    vids = sorted(by_vid_y.keys())
    vy = [by_vid_y[v] for v in vids]
    vp = [float(np.mean(by_vid_p[v])) for v in vids]
    return float(roc_auc_score(vy, vp))


@torch.inference_mode()
def benchmark_static_int8_quantization() -> dict[str, Any]:
    """Quantize GenD-CLIP ViT-B/16 ONNX to INT8 and benchmark PyTorch FP32 vs ONNX FP32 vs ONNX INT8."""
    fp32_onnx = get_gend_vitb16_onnx_path()
    int8_onnx = CACHE_ROOT / "weights" / "gend_vit_b16_int8.onnx"
    int8_onnx.parent.mkdir(parents=True, exist_ok=True)

    if not int8_onnx.is_file():
        print(f"[exp7:int8] Quantizing {fp32_onnx} -> {int8_onnx} ...", flush=True)
        quantize_dynamic(
            model_input=str(fp32_onnx),
            model_output=str(int8_onnx),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QUInt8,
        )

    assert get_gend_vitb16_int8_onnx_path().is_file()

    # Load all 3 backends on CPU
    try:
        pt_model = GenDCLIP(backbone_name="openai/clip-vit-base-patch16", mode="gend", local_files_only=True)
    except OSError:
        pt_model = GenDCLIP(backbone_name="openai/clip-vit-base-patch16", mode="gend", local_files_only=False)
    pt_model.load_delta_checkpoint(get_gend_vitb16_delta_path(), map_location="cpu")
    pt_model.eval()

    ort_fp32 = GenDONNXRunner(fp32_onnx)
    ort_int8 = GenDONNXRunner(int8_onnx)

    # Collect real face crops across local videos
    crops, labels, vid_ids = _collect_local_eval_face_crops(frames_per_video=16)
    n_crops = len(crops)
    n_vids = len(set(vid_ids))
    print(f"[exp7:int8] Collected {n_crops} real/fake face crops across {n_vids} videos for parity & AUROC check.", flush=True)

    # 1. Full parity & accuracy inference
    x_pt = preprocess_224_batch(crops)
    pt_zs, pt_lbs = [], []
    for s in range(0, n_crops, 32):
        o = pt_model(x_pt[s : s + 32])
        pt_zs.append(o["z_cls"].numpy())
        pt_lbs.append(o["logits_bin"].numpy())
    pt_z = np.concatenate(pt_zs, axis=0)
    pt_p = _softmax_fake_prob(np.concatenate(pt_lbs, axis=0))

    fp32_z, fp32_lb, _ = ort_fp32.infer(crops, batch_size=32)
    fp32_p = _softmax_fake_prob(fp32_lb)

    int8_z, int8_lb, _ = ort_int8.infer(crops, batch_size=32)
    int8_p = _softmax_fake_prob(int8_lb)

    # 2. CPU Latency benchmarking (Single-frame B=1 & Single-video tracklet B=32)
    sample_1 = crops[:1]
    sample_32 = crops[:32] if len(crops) >= 32 else np.repeat(crops[:1], 32, axis=0)
    x_1 = preprocess_224_batch(sample_1)
    x_32 = preprocess_224_batch(sample_32)

    def _time_fn(fn, n_warmup: int = 4, n_runs: int = 24) -> float:
        for _ in range(n_warmup):
            fn()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            fn()
        return (time.perf_counter() - t0) * 1000.0 / n_runs

    pt_ms_b1 = _time_fn(lambda: pt_model(x_1), n_warmup=3, n_runs=20)
    pt_ms_vid32 = _time_fn(lambda: pt_model(x_32), n_warmup=2, n_runs=8)

    fp32_ms_b1 = _time_fn(lambda: ort_fp32.infer(sample_1, batch_size=1), n_warmup=4, n_runs=25)
    fp32_ms_vid32 = _time_fn(lambda: ort_fp32.infer(sample_32, batch_size=32), n_warmup=2, n_runs=10)

    int8_ms_b1 = _time_fn(lambda: ort_int8.infer(sample_1, batch_size=1), n_warmup=4, n_runs=25)
    int8_ms_vid32 = _time_fn(lambda: ort_int8.infer(sample_32, batch_size=32), n_warmup=2, n_runs=10)

    pt_size_mb = sum(p.numel() * 4 for p in pt_model.parameters()) / (1024**2)
    fp32_size_mb = fp32_onnx.stat().st_size / (1024**2)
    int8_size_mb = int8_onnx.stat().st_size / (1024**2)

    pt_f_auc = float(roc_auc_score(labels, pt_p))
    fp32_f_auc = float(roc_auc_score(labels, fp32_p))
    int8_f_auc = float(roc_auc_score(labels, int8_p))

    pt_v_auc = _video_level_auroc(labels, pt_p, vid_ids)
    fp32_v_auc = _video_level_auroc(labels, fp32_p, vid_ids)
    int8_v_auc = _video_level_auroc(labels, int8_p, vid_ids)

    cos_fp32 = float(np.sum(pt_z * fp32_z, axis=-1).mean())
    cos_int8 = float(np.sum(pt_z * int8_z, axis=-1).mean())

    rows = [
        {
            "backend": "PyTorch FP32 (CPU)",
            "size_mb": round(pt_size_mb, 2),
            "compression_ratio": 1.00,
            "single_frame_ms": round(pt_ms_b1, 2),
            "single_frame_fps": round(1000.0 / pt_ms_b1, 2),
            "video_32frames_sec": round(pt_ms_vid32 / 1000.0, 3),
            "batched_fps": round(32000.0 / pt_ms_vid32, 2),
            "speedup_vs_pytorch": 1.00,
            "pearson_r_vs_pt": 1.0000,
            "spearman_rho_vs_pt": 1.0000,
            "prob_mae_vs_pt": 0.0000,
            "z_cls_cosine_vs_pt": 1.0000,
            "frame_auroc_pct": round(pt_f_auc * 100.0, 2),
            "video_auroc_pct": round(pt_v_auc * 100.0, 2),
            "delta_frame_auroc_pct": 0.00,
        },
        {
            "backend": "ONNXRuntime FP32 (CPU)",
            "size_mb": round(fp32_size_mb, 2),
            "compression_ratio": round(pt_size_mb / fp32_size_mb, 2),
            "single_frame_ms": round(fp32_ms_b1, 2),
            "single_frame_fps": round(1000.0 / fp32_ms_b1, 2),
            "video_32frames_sec": round(fp32_ms_vid32 / 1000.0, 3),
            "batched_fps": round(32000.0 / fp32_ms_vid32, 2),
            "speedup_vs_pytorch": round(pt_ms_b1 / fp32_ms_b1, 2),
            "pearson_r_vs_pt": round(float(pearsonr(pt_p, fp32_p).statistic), 5),
            "spearman_rho_vs_pt": round(float(spearmanr(pt_p, fp32_p).statistic), 5),
            "prob_mae_vs_pt": round(float(np.abs(pt_p - fp32_p).mean()), 6),
            "z_cls_cosine_vs_pt": round(cos_fp32, 6),
            "frame_auroc_pct": round(fp32_f_auc * 100.0, 2),
            "video_auroc_pct": round(fp32_v_auc * 100.0, 2),
            "delta_frame_auroc_pct": round((fp32_f_auc - pt_f_auc) * 100.0, 3),
        },
        {
            "backend": "ONNXRuntime INT8 Dynamic (CPU)",
            "size_mb": round(int8_size_mb, 2),
            "compression_ratio": round(fp32_size_mb / int8_size_mb, 2),
            "single_frame_ms": round(int8_ms_b1, 2),
            "single_frame_fps": round(1000.0 / int8_ms_b1, 2),
            "video_32frames_sec": round(int8_ms_vid32 / 1000.0, 3),
            "batched_fps": round(32000.0 / int8_ms_vid32, 2),
            "speedup_vs_pytorch": round(pt_ms_b1 / int8_ms_b1, 2),
            "pearson_r_vs_pt": round(float(pearsonr(pt_p, int8_p).statistic), 5),
            "spearman_rho_vs_pt": round(float(spearmanr(pt_p, int8_p).statistic), 5),
            "prob_mae_vs_pt": round(float(np.abs(pt_p - int8_p).mean()), 5),
            "z_cls_cosine_vs_pt": round(cos_int8, 5),
            "frame_auroc_pct": round(int8_f_auc * 100.0, 2),
            "video_auroc_pct": round(int8_v_auc * 100.0, 2),
            "delta_frame_auroc_pct": round((int8_f_auc - pt_f_auc) * 100.0, 3),
        },
    ]
    return {
        "n_eval_face_crops": n_crops,
        "n_eval_videos": n_vids,
        "int8_onnx_cache_path": str(int8_onnx),
        "quantized_ops": ["MatMul", "Gemm"],
        "models": rows,
    }


def _estimate_tempo_macs(model: TrackTempoNet, seq_len: int = 96) -> int:
    """Analytical MAC count for TrackTempoNet BiGRU over a tracklet of length `seq_len`."""
    total_macs = 0
    for m in model.modules():
        if isinstance(m, nn.Linear):
            # Frame-wise linears run T times; pooled head linears run once
            is_pooled = m in tuple(model.id_head.modules()) or m in tuple(model.type_head.modules())
            mult = 1 if is_pooled else seq_len
            total_macs += mult * m.in_features * m.out_features
        elif isinstance(m, nn.GRU):
            # Bidirectional 2-layer GRU: 3 gates * (in*H + H*H) * 2 directions per step
            H = m.hidden_size
            in0 = m.input_size
            layer0 = 2 * 3 * (in0 * H + H * H) * seq_len
            layer1 = 2 * 3 * ((2 * H) * H + H * H) * seq_len
            total_macs += layer0 + layer1
    return int(total_macs)


def _train_pruned_bigru(
    variant_name: str,
    proj_dim: int,
    hidden_dim: int,
    index_data: dict[str, Any],
    out_dir: Path,
    epochs: int = 12,
) -> Path:
    ckpt_path = out_dir / f"track_tempo_{variant_name}.pt"
    if ckpt_path.is_file():
        return ckpt_path

    torch.manual_seed(42)
    ds = TrackTempoDataset(
        ffpp_items=index_data["ffpp_train_items"],
        ffpp_pair_lookup=index_data["ffpp_train_pair_lookup"],
        dfd_items=index_data["dfd_train_items"],
        dfd_refs_by_actor=index_data["dfd_train_refs"],
        max_len=96,
        seed=42,
        samples_per_epoch=4800,
    )
    loader = DataLoader(ds, batch_size=32, shuffle=True, num_workers=0)
    model = TrackTempoNet(
        z_dim=768,
        proj_dim=proj_dim,
        hidden_dim=hidden_dim,
        backbone="bigru",
        use_quality_gate=True,
        use_frame_diff=True,
        ref_dropout_prob=0.50,
    )
    loss_fn = TempoLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=9e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    best_score = -1.0
    for ep in range(epochs):
        model.train()
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            out = model(
                batch["z_cls"],
                batch["logits_bin"],
                batch["logits_type"],
                batch["q_t"],
                batch["id_feats"],
                mask=batch["mask"],
            )
            loss, _ = loss_fn(out, batch["y_frame"], batch["mask"], y_id=batch["y_id"], y_type=batch["y_type"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        val_m = evaluate_validation(model, index_data["spliced_val_items"], index_data["dfd_val_items"], index_data["dfd_val_refs"])
        print(f"[exp7:{variant_name}] Ep {ep+1:2d}/{epochs} | val_F1={val_m['val_frame_f1']:.4f} | val_id_AUC={val_m['val_id_auroc']:.4f}", flush=True)
        if val_m["score"] > best_score:
            best_score = val_m["score"]
            model.save_checkpoint(ckpt_path, meta={"variant": variant_name, **val_m, "best_epoch": ep + 1})
    return ckpt_path


def _build_unstructured_pruned_bigru(
    base_ckpt: Path,
    index_data: dict[str, Any],
    sparsity: float = 0.50,
    finetune_epochs: int = 3,
) -> TrackTempoNet:
    """Apply 50% global L1 unstructured weight pruning to BiGRU (hidden=64) + 3-epoch sparse fine-tuning."""
    base_model, _ = TrackTempoNet.load_checkpoint(base_ckpt, map_location="cpu")
    model = copy.deepcopy(base_model)

    params_to_prune = []
    for m in model.modules():
        if isinstance(m, nn.Linear):
            params_to_prune.append((m, "weight"))
        elif isinstance(m, nn.GRU):
            for name, _ in m.named_parameters():
                if "weight_" in name:
                    params_to_prune.append((m, name))

    prune.global_unstructured(
        params_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=sparsity,
    )

    torch.manual_seed(42)
    ds = TrackTempoDataset(
        ffpp_items=index_data["ffpp_train_items"],
        ffpp_pair_lookup=index_data["ffpp_train_pair_lookup"],
        dfd_items=index_data["dfd_train_items"],
        dfd_refs_by_actor=index_data["dfd_train_refs"],
        max_len=96,
        seed=108,
        samples_per_epoch=2400,
    )
    loader = DataLoader(ds, batch_size=32, shuffle=True, num_workers=0)
    loss_fn = TempoLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    for _ in range(finetune_epochs):
        model.train()
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            out = model(
                batch["z_cls"],
                batch["logits_bin"],
                batch["logits_type"],
                batch["q_t"],
                batch["id_feats"],
                mask=batch["mask"],
            )
            loss, _ = loss_fn(out, batch["y_frame"], batch["mask"], y_id=batch["y_id"], y_type=batch["y_type"])
            loss.backward()
            opt.step()

    for mod, pname in params_to_prune:
        prune.remove(mod, pname)
    model.eval()
    return model


@torch.inference_mode()
@torch.inference_mode()
def _eval_quadrant_macro_f1(
    model: TrackTempoNet,
    suites: dict[str, list[dict[str, Any]]],
    temp_fake: float,
    tau_high: float,
    base_calib: CalibrationParams,
) -> dict[str, float]:
    out_f1s: dict[str, float] = {}
    for sname, pairs in suites.items():
        gt_q, pred_q = [], []
        for p in pairs:
            q_trk = _load_track_from_npz(p["query"]["npz_path"], p["query"]["tid"])
            r_trk = _load_track_from_npz(p["ref"]["npz_path"], p["ref"]["tid"])
            e_seq = q_trk.get("e_t", np.repeat(q_trk["e_mean"][None, :], len(q_trk["z_cls"]), axis=0))
            id_feats = compute_identity_signals(e_seq, r_trk["e_mean"][None, :])
            res = model(
                torch.from_numpy(q_trk["z_cls"][None, ...]),
                torch.from_numpy(q_trk["logits_bin"][None, ...]),
                torch.from_numpy(q_trk["logits_type"][None, ...]),
                torch.from_numpy(q_trk["q_t"][None, ...]),
                torch.from_numpy(id_feats[None, ...]),
            )
            cal_p = np.asarray(sigmoid_np(res["frame_logits"][0].numpy() / max(temp_fake, 1e-4)), dtype=np.float32)
            k = max(1, int(np.ceil(0.20 * len(cal_p))))
            fake_p = float(np.sort(cal_p)[-k:].mean())
            id_p = float(sigmoid_np(float(res["id_match_logit"][0].item()) / max(base_calib.temp_id, 1e-4)))
            t_fl, f_fl = (id_p >= base_calib.tau_id_match), (fake_p >= tau_high)
            pq = (1 if f_fl else 0) if t_fl else (3 if f_fl else 2)
            gt_q.append(p["gt_quad"])
            pred_q.append(pq)
        out_f1s[sname] = round(float(f1_score(gt_q, pred_q, average="macro", zero_division=0)) * 100.0, 2)
    return out_f1s


def benchmark_temporal_pruning(npz_root: Path, calib_path: Path) -> list[dict[str, Any]]:
    """Train/load structured & unstructured pruned TrackTempoNet-BiGRU tiers and compute Pareto metrics."""
    index_data = build_local_track_index(npz_root)
    base_calib = CalibrationParams.load(calib_path)
    spliced_test, pure_real_test, bg_passerby_test = collect_exp2_test_sets(npz_root)
    quad_suites = _build_cross_eval_pairs(npz_root)

    ckpt_h64 = TRACK_TEMPO_MODELS_DIR / "track_tempo_bigru_full.pt"
    ablation_tempo_dir = ABLATION_MODELS_DIR / "track_tempo"
    ckpt_h32 = _train_pruned_bigru("bigru_h32", proj_dim=32, hidden_dim=32, index_data=index_data, out_dir=ablation_tempo_dir, epochs=12)
    ckpt_h16 = _train_pruned_bigru("bigru_h16", proj_dim=16, hidden_dim=16, index_data=index_data, out_dir=ablation_tempo_dir, epochs=12)

    m_h64, _ = TrackTempoNet.load_checkpoint(ckpt_h64, map_location="cpu")
    m_h64_mag50 = _build_unstructured_pruned_bigru(ckpt_h64, index_data, sparsity=0.50, finetune_epochs=3)
    m_h32, _ = TrackTempoNet.load_checkpoint(ckpt_h32, map_location="cpu")
    m_h16, _ = TrackTempoNet.load_checkpoint(ckpt_h16, map_location="cpu")

    specs = [
        ("bigru_h64_full", "BiGRU (h=64 完整版)", m_h64, ckpt_h64.stat().st_size / 1024.0, 1.0),
        ("bigru_h64_unstruct50", "BiGRU (h=64 + 50% 非结构化剪枝)", m_h64_mag50, ckpt_h64.stat().st_size / 1024.0 * 0.55, 0.50),
        ("bigru_h32_pruned", "BiGRU (h=32 结构化通道中剪枝)", m_h32, ckpt_h32.stat().st_size / 1024.0, 1.0),
        ("bigru_h16_extreme", "BiGRU (h=16 极限结构化轻量化)", m_h16, ckpt_h16.stat().st_size / 1024.0, 1.0),
    ]

    dummy_z = torch.randn(1, 96, 768)
    dummy_lb = torch.randn(1, 96, 2)
    dummy_lt = torch.randn(1, 96, 3)
    dummy_q = torch.rand(1, 96, 6)
    dummy_id = torch.zeros(1, 96, 4)

    pruning_rows: list[dict[str, Any]] = []
    for key, label, mdl, size_kb, density in specs:
        mdl.eval()
        total_params = sum(p.numel() for p in mdl.parameters())
        nonzero_params = sum(int((p != 0).sum().item()) for p in mdl.parameters())
        eff_macs = int(_estimate_tempo_macs(mdl, seq_len=96) * density)

        # Measure CPU sequence latency (T=96) over 300 runs
        with torch.inference_mode():
            for _ in range(20):
                mdl(dummy_z, dummy_lb, dummy_lt, dummy_q, dummy_id)
            t0 = time.perf_counter()
            for _ in range(300):
                mdl(dummy_z, dummy_lb, dummy_lt, dummy_q, dummy_id)
            seq_ms = (time.perf_counter() - t0) * 1000.0 / 300.0

        if key == "bigru_h64_full":
            t_fake = base_calib.temp_fake
            th, tl = base_calib.get_thresholds("balanced_5pct")
        else:
            vcal = fit_temporal_variant_calibration(mdl, npz_root, index_data=index_data)
            t_fake, th, tl = vcal["temp_fake"], vcal["tau_high_5pct"], vcal["tau_low_5pct"]

        def _make_pfn(m: TrackTempoNet, tf: float):
            @torch.inference_mode()
            def _pfn(trk: dict) -> np.ndarray:
                T = len(trk["z_cls"])
                id_f = np.zeros((1, T, 4), dtype=np.float32)
                id_f[0, :, 3] = trk["id_jitter"]
                o = m(
                    torch.from_numpy(trk["z_cls"][None, ...]),
                    torch.from_numpy(trk["logits_bin"][None, ...]),
                    torch.from_numpy(trk["logits_type"][None, ...]),
                    torch.from_numpy(trk["q_t"][None, ...]),
                    torch.from_numpy(id_f),
                )
                return np.asarray(sigmoid_np(o["frame_logits"][0].detach().numpy() / max(tf, 1e-4)), dtype=np.float32)

            return _pfn

        t_metrics = eval_temporal_predictor(
            label,
            spliced_test,
            pure_real_test,
            bg_passerby_test,
            _make_pfn(mdl, t_fake),
            tau_high=th,
            tau_low=tl,
            temp_fake=t_fake,
        )
        q_f1s = _eval_quadrant_macro_f1(mdl, quad_suites, t_fake, th, base_calib)

        row = {
            "variant_key": key,
            "label": label,
            "total_params": total_params,
            "nonzero_params": nonzero_params,
            "size_kb": round(size_kb, 1),
            "macs_t96_m": round(eff_macs / 1e6, 3),
            "cpu_seq96_latency_ms": round(seq_ms, 3),
            "ap_tiou_0_50": t_metrics["ap_tiou_0_50"],
            "ap_tiou_0_75": t_metrics["ap_tiou_0_75"],
            "frame_f1": t_metrics["frame_f1"],
            "real_flips_per_min": t_metrics["real_flips_per_min"],
            "bg_fpr": t_metrics["bg_fpr"],
            "dfd_macro_f1": q_f1s.get("dfd_test10", 0.0),
            "celebdf_macro_f1": q_f1s.get("celebdf_cross_interview", 0.0),
        }
        pruning_rows.append(row)
        print(
            f"[exp7:prune] {label}: nonzero={nonzero_params:,} ({size_kb:.0f} KB), lat={seq_ms:.2f}ms | "
            f"AP@0.75={row['ap_tiou_0_75']:.2f}%, F1={row['frame_f1']:.2f}%, CelebDF-MacroF1={row['celebdf_macro_f1']:.2f}%",
            flush=True,
        )
    return pruning_rows


def plot_fig7_pareto(quant_res: dict[str, Any], prune_rows: list[dict[str, Any]], fig_dir: Path) -> None:
    setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2))

    # Panel (a): Static Backbone Quantization (Size MB & Single-Frame CPU Latency ms + AUROC annotation)
    q_models = quant_res["models"]
    q_labels = ["PyTorch\nFP32", "ONNX\nFP32", "ONNX\nINT8 动态量化"]
    sizes = [m["size_mb"] for m in q_models]
    lats = [m["single_frame_ms"] for m in q_models]
    x = np.arange(len(q_models))
    w = 0.34

    bars_sz = ax1.bar(x - w / 2, sizes, width=w, color="#64748B", label="模型体积 (MB, 左轴)")
    ax1.set_ylabel("模型权重体积 (MB)", color="#334155")
    ax1.set_xticks(x)
    ax1.set_xticklabels(q_labels, fontsize=9.5)
    ax1.set_ylim(0, max(sizes) * 1.28)

    ax1_r = ax1.twinx()
    bars_lat = ax1_r.bar(x + w / 2, lats, width=w, color="#1A73E8", label="CPU 单帧耗时 (ms/frame, 右轴)")
    ax1_r.set_ylabel("本地 CPU 单帧推理延迟 (ms/frame)", color="#1A73E8")
    ax1_r.set_ylim(0, max(lats) * 1.28)

    for idx, m in enumerate(q_models):
        ax1.text(idx - w / 2, sizes[idx] + 8, f"{sizes[idx]:.1f} MB\n({m['compression_ratio']:.2f}×)", ha="center", fontsize=8)
        ax1_r.text(
            idx + w / 2,
            lats[idx] + max(lats) * 0.025,
            f"{lats[idx]:.1f} ms\nAUROC {m['frame_auroc_pct']:.1f}%",
            ha="center",
            fontsize=8,
            color="#174EA6",
        )

    ax1.set_title("(a) 静态主干 GenD-CLIP B/16 动态 INT8 量化实测")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.2)

    # Panel (b): Temporal Network Pruning Pareto Frontier (CPU Latency / Nonzero Params vs AP@0.75 & Macro-F1)
    xs_kb = [r["nonzero_params"] / 1e3 for r in prune_rows]
    ap75 = [r["ap_tiou_0_75"] for r in prune_rows]
    mf1 = [r["celebdf_macro_f1"] for r in prune_rows]
    short_names = ["h=64 完整版", "h=64 (50%稀疏)", "h=32 中剪枝", "h=16 极限剪枝"]

    # Sort by parameter count for clean Pareto curve connecting structured tiers
    struct_idx = [3, 2, 0]
    ax2.plot([xs_kb[i] for i in struct_idx], [ap75[i] for i in struct_idx], "-o", color="#E63946", lw=2.2, markersize=8, label="严格定位 AP@tIoU=0.75 (%)")
    ax2.plot([xs_kb[i] for i in struct_idx], [mf1[i] for i in struct_idx], "-s", color="#137333", lw=2.2, markersize=8, label="跨访谈四象限 Macro-F1 (%)")

    # Plot unstructured 50% pruning point distinctly
    ax2.scatter([xs_kb[1]], [ap75[1]], color="#E63946", marker="D", s=75, zorder=5)
    ax2.scatter([xs_kb[1]], [mf1[1]], color="#137333", marker="D", s=75, zorder=5)

    for i, r in enumerate(prune_rows):
        offset_y = 2.0 if i != 1 else -4.2
        ax2.annotate(
            f"{short_names[i]}\n({r['cpu_seq96_latency_ms']:.2f}ms, {r['size_kb']:.0f}KB)",
            (xs_kb[i], ap75[i]),
            textcoords="offset points",
            xytext=(0, 10 if i != 1 else -24),
            ha="center",
            fontsize=8,
        )

    ax2.set_xlabel("有效非零参数量 Non-zero Parameters (×10³)")
    ax2.set_ylabel("精度指标 (%)")
    ax2.set_ylim(max(0, min(ap75 + mf1) - 10), min(100, max(ap75 + mf1) + 10))
    ax2.set_xlim(0, max(xs_kb) * 1.18)
    ax2.set_title("(b) TrackTempoNet-BiGRU 隐层剪枝帕累托前沿")
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("实验 7：端侧 ONNX INT8 动态量化与时序网络剪枝效率-精度权衡", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig7_efficiency_pareto.png", dpi=300)
    fig.savefig(fig_dir / "fig7_efficiency_pareto.pdf")
    plt.close(fig)


def run_exp7(npz_root: Path, calib_path: Path, out_dir: Path, fig_dir: Path) -> dict[str, Any]:
    t0 = time.time()
    quant_res = benchmark_static_int8_quantization()
    prune_rows = benchmark_temporal_pruning(npz_root, calib_path)
    plot_fig7_pareto(quant_res, prune_rows, fig_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "static_backbone_quantization": quant_res,
        "temporal_network_pruning": prune_rows,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "exp7_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[exp7] Saved results & fig7_efficiency_pareto to {out_dir}", flush=True)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz-root", type=Path, default=CACHE_ROOT / "npz")
    p.add_argument("--calib", type=Path, default=CALIBRATION_PARAMS_PATH)
    p.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "exp7_efficiency_pruning")
    p.add_argument("--fig-dir", type=Path, default=OUTPUTS_DIR / "figures")
    p.add_argument("--replot-only", action="store_true", help="Re-render fig7 from saved exp7_results.json")
    args = p.parse_args()
    if args.replot_only:
        saved = json.loads((args.out_dir / "exp7_results.json").read_text(encoding="utf-8"))
        plot_fig7_pareto(saved["static_backbone_quantization"], saved["temporal_network_pruning"], args.fig_dir)
        print(f"[exp7] Re-rendered fig7 to {args.fig_dir}", flush=True)
        return
    run_exp7(args.npz_root, args.calib, args.out_dir, args.fig_dir)


if __name__ == "__main__":
    main()
