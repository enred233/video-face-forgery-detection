"""Experiment 2: Temporal localization (AP@tIoU=0.5, F1) & real-clip flicker / BG-FPR ablation."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score

from eval.metrics_utils import compute_flips_per_min, compute_temporal_ap
from eval.plot_style import setup_plot_style
from src.calibration.calibrator import CalibrationParams, sigmoid_np
from src.calibration.decision import decode_hysteresis_intervals
from src.config import BASELINE0_DIR, CACHE_ROOT, CALIBRATION_PARAMS_PATH, OUTPUTS_DIR, TRACK_TEMPO_MODELS_DIR
from src.models.track_tempo import TrackTempoNet
from train.train_track_tempo import _load_track_from_npz


def _ema_smooth(probs: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    out = np.empty_like(probs, dtype=np.float32)
    cur = float(probs[0]) if len(probs) else 0.0
    for i, v in enumerate(probs):
        cur = alpha * float(v) + (1.0 - alpha) * cur
        out[i] = cur
    return out


def _eval_temporal_predictor(
    name: str,
    spliced_test: list[dict],
    pure_real_test: list[dict],
    bg_passerby_test: list[dict],
    prob_fn,
    tau_high: float = 0.50,
    tau_low: float = 0.325,
) -> dict[str, Any]:
    gt_map = {it["video_id"]: (it["spliced_meta"]["t_start"], it["spliced_meta"]["t_end"]) for it in spliced_test}
    seg_preds = []
    all_yf, all_pf = [], []

    for it in spliced_test:
        trk = _load_track_from_npz(it["npz_path"], it["tid"])
        ts = trk["timestamps"]
        fi = trk["frame_indices"]
        probs = prob_fn(trk)
        meta = it["spliced_meta"]
        yf = ((ts >= meta["t_start"]) & (ts <= meta["t_end"])).astype(np.int32)
        pf = (probs >= tau_high).astype(np.int32)
        all_yf.append(yf)
        all_pf.append(pf)

        ivs = decode_hysteresis_intervals(ts, fi, probs, tau_high=tau_high, tau_low=tau_low, min_duration_sec=0.5, merge_gap_sec=0.3)
        for iv in ivs:
            seg_preds.append({
                "video_id": it["video_id"],
                "t_start": iv.t_start,
                "t_end": iv.t_end,
                "score": iv.mean_prob,
            })

    ap03 = compute_temporal_ap(seg_preds, gt_map, iou_thresh=0.30)
    ap05 = compute_temporal_ap(seg_preds, gt_map, iou_thresh=0.50)
    ap075 = compute_temporal_ap(seg_preds, gt_map, iou_thresh=0.75)
    frame_f1 = float(f1_score(np.concatenate(all_yf), np.concatenate(all_pf), zero_division=0)) if all_yf else 0.0

    # Real clip flicker (Flips/min) & real FPR
    flips_list, real_fp, real_tot = [], 0, 0
    for it in pure_real_test:
        trk = _load_track_from_npz(it["npz_path"], it["tid"])
        probs = prob_fn(trk)
        b = (probs >= tau_high).astype(np.int32)
        dur = float(trk["timestamps"][-1] - trk["timestamps"][0]) if len(trk["timestamps"]) > 1 else 1.0
        flips_list.append(compute_flips_per_min(b, max(dur, 0.5)))
        real_fp += int(b.sum())
        real_tot += int(len(b))

    # Background passerby FPR in multi-face fake clips
    bg_fp, bg_tot = 0, 0
    for it in bg_passerby_test:
        trk = _load_track_from_npz(it["npz_path"], it["tid"])
        probs = prob_fn(trk)
        # Apply size <48px abstain consistent with system
        valid = trk["min_sides"] >= 48.0
        b = (probs >= tau_high) & valid
        bg_fp += int(b.sum())
        bg_tot += int(len(probs))

    return {
        "method": name,
        "ap_tiou_0_30": round(ap03 * 100.0, 2),
        "ap_tiou_0_50": round(ap05 * 100.0, 2),
        "ap_tiou_0_75": round(ap075 * 100.0, 2),
        "frame_f1": round(frame_f1 * 100.0, 2),
        "real_flips_per_min": round(float(np.mean(flips_list)) if flips_list else 0.0, 2),
        "real_frame_fpr": round(100.0 * real_fp / max(real_tot, 1), 2),
        "bg_fpr": round(100.0 * bg_fp / max(bg_tot, 1), 2),
        "n_spliced": len(spliced_test),
        "n_pure_real": len(pure_real_test),
        "n_bg_tracks": len(bg_passerby_test),
    }


def _baseline0_sample_metrics() -> dict[str, Any]:
    """Read Baseline 0 sample metrics from outputs/yunet_b4_ffpp/scores.csv for reference."""
    scores_csv = BASELINE0_DIR / "scores.csv"
    if not scores_csv.is_file():
        return {}
    by_clip = defaultdict(list)
    with scores_csv.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] == "original":
                by_clip[r["clip"]].append((int(r["frame"]), float(r["fake_score"])))
    flips = []
    for clip, rows in by_clip.items():
        rows.sort()
        # Take max-face or primary face sequence
        by_f = defaultdict(list)
        for fr, s in rows:
            by_f[fr].append(s)
        seq = np.array([by_f[k][0] >= 0.5 for k in sorted(by_f)], dtype=np.int32)
        dur = len(seq) / 30.0
        flips.append(compute_flips_per_min(seq, dur))
    return {"sample_original_flips_per_min": round(float(np.mean(flips)) if flips else 0.0, 2)}


@torch.inference_mode()
def run_exp2(npz_root: Path, calib_path: Path, out_dir: Path, fig_dir: Path) -> list[dict[str, Any]]:
    setup_plot_style()
    calib = CalibrationParams.load(calib_path)
    tau_high, tau_low = calib.get_thresholds("balanced_5pct")

    records = json.loads((npz_root / "track_index.json").read_text(encoding="utf-8"))
    spliced_test, pure_real_test, bg_passerby_test = [], [], []

    for r in records:
        npz_p = npz_root / r["track_npz"]
        if not npz_p.is_file():
            continue
        with np.load(npz_p, allow_pickle=False) as d:
            tids = [int(x) for x in d["track_ids"]]
        if not tids:
            continue

        if r["dataset"] == "spliced" and r["split"] == "test":
            spliced_test.append({"video_id": r["video_id"], "npz_path": npz_p, "tid": tids[0], "spliced_meta": r["spliced_meta"]})
        elif r["dataset"] == "ffpp" and r["split"] == "test":
            if r["method"] == "original":
                pure_real_test.append({"npz_path": npz_p, "tid": tids[0]})
            elif r["method"] != "FaceShifter":
                for tid in tids:
                    trk = _load_track_from_npz(npz_p, tid)
                    if float(trk["is_fg"].mean()) < 0.3 and len(trk["z_cls"]) >= 8:
                        bg_passerby_test.append({"npz_path": npz_p, "tid": tid})

    def _static_prob(trk: dict) -> np.ndarray:
        lb = trk["logits_bin"].astype(np.float64)
        lb = lb - lb.max(axis=-1, keepdims=True)
        ex = np.exp(lb)
        return (ex[:, 1] / np.maximum(ex.sum(axis=-1), 1e-8)).astype(np.float32)

    results = []
    # 1. Single-frame GenD-CLIP (unsmoothed)
    results.append(_eval_temporal_predictor("GenD-CLIP 单帧 (无平滑)", spliced_test, pure_real_test, bg_passerby_test, _static_prob, 0.50, 0.50))
    # 2. Moving-average EMA
    results.append(_eval_temporal_predictor("GenD-CLIP + EMA 平滑", spliced_test, pure_real_test, bg_passerby_test, lambda trk: _ema_smooth(_static_prob(trk), 0.25), 0.50, 0.35))

    # 3. TrackTempoNet variants
    model_specs = [
        ("bigru_full", "TrackTempoNet-BiGRU (Ours)"),
        ("tcn_full", "TrackTempoNet-1D-TCN"),
        ("transformer_full", "TrackTempoNet-Transformer"),
        ("bigru_no_qgate", "BiGRU (w/o 画质门控 q_t)"),
        ("bigru_no_diff", "BiGRU (w/o 帧间差分)"),
    ]
    for vkey, label in model_specs:
        ckpt_p = TRACK_TEMPO_MODELS_DIR / f"track_tempo_{vkey}.pt"
        if not ckpt_p.is_file():
            continue
        mdl, _ = TrackTempoNet.load_checkpoint(ckpt_p, map_location="cpu")
        mdl.eval()

        def _make_fn(m: TrackTempoNet, temp: float):
            def _fn(trk: dict) -> np.ndarray:
                T = len(trk["z_cls"])
                id_f = np.zeros((1, T, 4), dtype=np.float32)
                id_f[0, :, 3] = trk["id_jitter"]
                out = m(
                    torch.from_numpy(trk["z_cls"][None, ...]),
                    torch.from_numpy(trk["logits_bin"][None, ...]),
                    torch.from_numpy(trk["logits_type"][None, ...]),
                    torch.from_numpy(trk["q_t"][None, ...]),
                    torch.from_numpy(id_f),
                )
                return np.asarray(sigmoid_np(out["frame_logits"][0].numpy() / max(temp, 1e-4)), dtype=np.float32)
            return _fn

        t_scale = calib.temp_fake if vkey == "bigru_full" else 1.0
        th, tl = (tau_high, tau_low) if vkey == "bigru_full" else (0.50, 0.325)
        results.append(_eval_temporal_predictor(label, spliced_test, pure_real_test, bg_passerby_test, _make_fn(mdl, t_scale), th, tl))

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"results": results, "baseline0_sample_reference": _baseline0_sample_metrics()}
    (out_dir / "exp2_temporal_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plot Figure 2: Dual-panel (Left: AP@tIoU=0.5 & Frame F1; Right: Real Flips/min & BG-FPR)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    names = [r["method"] for r in results]
    y_pos = np.arange(len(names))

    ap05s = [r["ap_tiou_0_50"] for r in results]
    f1s = [r["frame_f1"] for r in results]
    ax1.barh(y_pos - 0.18, ap05s, height=0.35, label="段级 AP@tIoU=0.5 (%)", color="#E63946")
    ax1.barh(y_pos + 0.18, f1s, height=0.35, label="帧级 F1 (%)", color="#457B9D")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 108)
    ax1.set_xlabel("准确率 / 定位精度 (%)")
    ax1.set_title(f"(a) 局部混剪时段定位精度 (FF++ Test {len(spliced_test)}段)")
    ax1.legend(loc="lower right", fontsize=8.5)
    for yi, (a, f) in enumerate(zip(ap05s, f1s)):
        ax1.text(a + 1, yi - 0.18, f"{a:.1f}", va="center", fontsize=8)
        ax1.text(f + 1, yi + 0.18, f"{f:.1f}", va="center", fontsize=8)

    flips = [r["real_flips_per_min"] for r in results]
    bg_fprs = [r["bg_fpr"] for r in results]
    ax2.barh(y_pos - 0.18, flips, height=0.35, label="真片频闪 (Flips/min, 越低越好)", color="#F59E0B")
    ax2.barh(y_pos + 0.18, bg_fprs, height=0.35, label="多人背景路人误报 BG-FPR (%, 越低越好)", color="#64748B")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(names))
    ax2.invert_yaxis()
    ax2.set_xlabel("频闪次数 (Flips/min) / 背景误报率 (%)")
    ax2.set_title("(b) 真实视频抗频闪与多人背景抑制")
    ax2.legend(loc="lower right", fontsize=8.5)
    for yi, (fl, bg) in enumerate(zip(flips, bg_fprs)):
        ax2.text(fl + 0.4, yi - 0.18, f"{fl:.1f}", va="center", fontsize=8)
        ax2.text(bg + 0.4, yi + 0.18, f"{bg:.1f}%", va="center", fontsize=8)

    fig.suptitle("实验 2：TrackTempoNet 时序定位精度与结构消融对比", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig2_exp2_temporal_localization.png", dpi=300)
    fig.savefig(fig_dir / "fig2_exp2_temporal_localization.pdf")
    plt.close(fig)
    print(f"[exp2] Saved temporal results & fig2 to {out_dir}", flush=True)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz-root", type=Path, default=CACHE_ROOT / "npz")
    p.add_argument("--calib", type=Path, default=CALIBRATION_PARAMS_PATH)
    p.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "exp2_temporal_loc")
    p.add_argument("--fig-dir", type=Path, default=OUTPUTS_DIR / "figures")
    args = p.parse_args()
    run_exp2(args.npz_root, args.calib, args.out_dir, args.fig_dir)


if __name__ == "__main__":
    main()
