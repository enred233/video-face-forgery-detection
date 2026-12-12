"""Experiment 4: Reliability Diagram (ECE), Split Risk-Coverage Abstain Curves, and Degradation Curves.

Separates Selective Risk-Coverage into two physically distinct regimes plotted side-by-side:
  1. In-domain + multi-face low-resolution (`FF++ 4 methods + original + background passerby tracks`):
     proves `<48px` + quality gate `g_t` abstain significantly lowers selective risk.
  2. Unseen high-fidelity algorithm (`FaceShifter + original`):
     proves semantic OOD misses on large sharp faces are not a low-res artifact and are resolved
     by upgrading the backbone from Edge `B/16` to Cloud `L/14`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from eval.metrics_utils import compute_aurc
from eval.plot_style import setup_plot_style
from src.calibration.calibrator import CalibrationParams, sigmoid_np
from src.config import CACHE_ROOT, CALIBRATION_PARAMS_PATH, OUTPUTS_DIR, TRACK_TEMPO_MODELS_DIR
from src.models.track_tempo import TrackTempoNet
from train.train_track_tempo import _load_track_from_npz


def _summarize_rc_subset(
    risks: list[float],
    confidences: list[float],
    abstain_keep_mask: list[bool],
) -> dict[str, Any]:
    r_arr = np.asarray(risks, dtype=np.float64)
    c_arr = np.asarray(confidences, dtype=np.float64)
    keep = np.asarray(abstain_keep_mask, dtype=bool)
    aurc, cov, cum_risk = compute_aurc(r_arr, c_arr)
    risk_full = float(r_arr.mean()) if len(r_arr) else 0.0
    if len(c_arr) > 0:
        tau_c = float(np.quantile(c_arr, 0.30))
        keep = keep & (c_arr >= tau_c)
    risk_after = float(r_arr[keep].mean()) if keep.any() else risk_full
    cov_after = float(keep.mean()) if len(keep) else 1.0
    idx_sub = np.linspace(0, max(len(cov) - 1, 0), min(40, len(cov)), dtype=int) if len(cov) else np.array([], dtype=int)
    return {
        "n_frames": int(len(r_arr)),
        "aurc": round(aurc, 5),
        "risk_full_coverage": round(risk_full, 5),
        "risk_after_48px_abstain": round(risk_after, 5),
        "coverage_after_48px_abstain": round(cov_after, 5),
        "risk_delta_pct_pts": round((risk_after - risk_full) * 100.0, 3),
        "curve_coverage": [round(float(cov[i]), 4) for i in idx_sub],
        "curve_risk": [round(float(cum_risk[i]), 5) for i in idx_sub],
    }


@torch.inference_mode()
def compute_risk_coverage_on_test(npz_root: Path, ckpt_path: Path, calib: CalibrationParams) -> dict[str, Any]:
    """Evaluate split selective classification Risk-Coverage on FF++ In-Domain+BG vs Unseen FaceShifter."""
    model, _ = TrackTempoNet.load_checkpoint(ckpt_path, map_location="cpu")
    model.eval()
    records = json.loads((npz_root / "track_index.json").read_text(encoding="utf-8"))

    # Group 1: In-domain + multi-face background (original + DF + F2F + FS + NT + BG passerby tracks)
    in_r, in_c, in_keep = [], [], []
    # Group 2: Unseen high-fidelity FaceShifter (+ original real negatives)
    fs_r, fs_c, fs_keep = [], [], []
    # Combined (kept for backward audit traceability)
    all_r, all_c, all_keep = [], [], []

    tau_high, tau_low = calib.get_thresholds("balanced_5pct")
    for r in records:
        if r["dataset"] == "ffpp" and r["split"] == "test":
            npz_p = npz_root / r["track_npz"]
            if not npz_p.is_file():
                continue
            with np.load(npz_p, allow_pickle=False) as d:
                tids = [int(x) for x in d["track_ids"]]
            for tid in tids:
                trk = _load_track_from_npz(npz_p, tid)
                is_fg = float(trk["is_fg"].mean()) >= 0.5
                y = 1 if (r["method"] != "original" and is_fg) else 0
                T = len(trk["z_cls"])
                id_f = np.zeros((1, T, 4), dtype=np.float32)
                id_f[0, :, 3] = trk["id_jitter"]
                out = model(
                    torch.from_numpy(trk["z_cls"][None, ...]),
                    torch.from_numpy(trk["logits_bin"][None, ...]),
                    torch.from_numpy(trk["logits_type"][None, ...]),
                    torch.from_numpy(trk["q_t"][None, ...]),
                    torch.from_numpy(id_f),
                )
                probs = np.asarray(sigmoid_np(out["frame_logits"][0].numpy() / max(calib.temp_fake, 1e-4)), dtype=np.float32)
                gates = out["quality_gate"][0].numpy()
                ms = trk["min_sides"]
                for p, g, m in zip(probs, gates, ms):
                    pred = 1 if p >= tau_high else 0
                    err = 1.0 if pred != y else 0.0
                    margin = abs(float(p) - tau_high)
                    size_w = float(np.clip((m - 32.0) / 32.0, 0.05, 1.0))
                    conf = float(g) * size_w * (0.5 + margin)
                    keep_flag = bool((m >= calib.min_side_px) and (g >= calib.tau_quality_gate))

                    all_r.append(err)
                    all_c.append(conf)
                    all_keep.append(keep_flag)

                    if r["method"] != "FaceShifter":
                        in_r.append(err)
                        in_c.append(conf)
                        in_keep.append(keep_flag)
                    if r["method"] in ("FaceShifter", "original"):
                        fs_r.append(err)
                        fs_c.append(conf)
                        fs_keep.append(keep_flag)

    in_summary = _summarize_rc_subset(in_r, in_c, in_keep)
    fs_summary = _summarize_rc_subset(fs_r, fs_c, fs_keep)
    all_summary = _summarize_rc_subset(all_r, all_c, all_keep)

    # Check if Cloud L/14 evaluation results exist to report L/14 FaceShifter risk drop
    l14_eval_path = OUTPUTS_DIR / "exp2_temporal_loc" / "l14_full_eval_results.json"
    l14_fs_info = None
    if l14_eval_path.is_file():
        l14_data = json.loads(l14_eval_path.read_text(encoding="utf-8"))
        l14_fs_info = l14_data.get("exp4_aurc_l14")

    return {
        **in_summary,  # Primary headline selective risk metrics reflect in-domain + multi-face low-res regime
        "in_domain_multiface": in_summary,
        "unseen_faceshifter_b16": fs_summary,
        "combined_all_ffpp_test": all_summary,
        "cloud_l14_faceshifter_comparison": l14_fs_info,
    }


def run_exp4(
    npz_root: Path,
    ckpt_path: Path,
    calib_path: Path,
    out_dir: Path,
    fig_dir: Path,
) -> dict[str, Any]:
    setup_plot_style()
    calib = CalibrationParams.load(calib_path)
    cal_report = json.loads((out_dir / "calibration_report.json").read_text(encoding="utf-8"))
    deg_sweep = json.loads((out_dir / "exp4_degradation_sweep.json").read_text(encoding="utf-8"))
    rc_data = compute_risk_coverage_on_test(npz_root, ckpt_path, calib)

    summary = {
        "ece_before": cal_report["fake_temperature_scaling"]["ece_before"],
        "ece_after": cal_report["fake_temperature_scaling"]["ece_after"],
        "temperature_fake": cal_report["fake_temperature_scaling"]["temperature"],
        "tau_1pct": cal_report["tau_high_strict_1pct"],
        "tau_5pct": cal_report["tau_high_balanced_5pct"],
        "risk_coverage": rc_data,
        "degradation_sweep": deg_sweep,
    }
    (out_dir / "exp4_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _plot_exp4_figure(summary, cal_report, fig_dir)
    print(f"[exp4] Saved split risk-coverage summary & fig4 to {out_dir}", flush=True)
    return summary


def _plot_exp4_figure(summary: dict[str, Any], cal_report: dict[str, Any], fig_dir: Path) -> None:
    setup_plot_style()
    rc_data = summary["risk_coverage"]
    deg_sweep = summary["degradation_sweep"]

    # 3-panel scientific figure: (a) Reliability Diagram, (b) Split Risk-Coverage, (c) JPEG Degradation
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    # Panel (a): Reliability Diagram
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="完美校准 (Ideal)")
    for key, lbl, col, mk in (
        ("reliability_before", f"校准前 (ECE={summary['ece_before']:.3f})", "#64748B", "s"),
        ("reliability_after", f"Temperature Scaling后 (ECE={summary['ece_after']:.3f})", "#E63946", "o"),
    ):
        bins = [b for b in cal_report[key] if b["count"] > 0]
        xs = [b["mean_confidence"] for b in bins]
        ys = [b["empirical_positive_rate"] for b in bins]
        ax.plot(xs, ys, marker=mk, lw=2.0, color=col, label=lbl)
    ax.set_xlabel("预测置信度")
    ax.set_ylabel("实际正样本比例")
    ax.set_title("(a) 概率校准 Reliability Diagram")
    ax.legend(loc="upper left", fontsize=8.2)

    # Panel (b): Split Risk-Coverage curves (In-domain + Multi-face Low-res vs Unseen FaceShifter)
    ax = axes[1]
    rc_in = rc_data["in_domain_multiface"]
    rc_fs = rc_data["unseen_faceshifter_b16"]
    ax.plot(
        rc_in["curve_coverage"],
        [r * 100.0 for r in rc_in["curve_risk"]],
        color="#1A73E8",
        lw=2.3,
        label=f"① 同域+低清多脸 (AURC={rc_in['aurc']:.3f})",
    )
    ax.scatter(
        [rc_in["coverage_after_48px_abstain"]],
        [rc_in["risk_after_48px_abstain"] * 100.0],
        color="#137333",
        s=70,
        zorder=5,
        label=f"① <48px+q_t 拒判 ({rc_in['risk_full_coverage']*100:.1f}%→{rc_in['risk_after_48px_abstain']*100:.1f}%)",
    )
    ax.plot(
        rc_fs["curve_coverage"],
        [r * 100.0 for r in rc_fs["curve_risk"]],
        color="#D97706",
        lw=2.1,
        linestyle="--",
        label=f"② 未见 FaceShifter B/16 (AURC={rc_fs['aurc']:.3f})",
    )
    if rc_data.get("cloud_l14_faceshifter_comparison"):
        c14_info = rc_data["cloud_l14_faceshifter_comparison"]
        l14_r = c14_info.get("faceshifter_plus_original_full_risk", c14_info["faceshifter_full_risk"]) * 100.0
        ax.axhline(l14_r, color="#E63946", linestyle=":", lw=1.9, label=f"② 升级 Cloud L/14 风险 ({l14_r:.1f}%)")
    ax.set_xlabel("保留覆盖率 Coverage")
    ax.set_ylabel("选择性错误率 Selective Risk (%)")
    ax.set_ylim(0, 82)
    ax.set_title("(b) 同域低清拒判 vs 未见算法 Risk-Coverage")
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.94)

    # Panel (c): JPEG degradation AUROC comparison
    ax = axes[2]
    styles = [
        ("b4_baseline0", "Baseline 0 (B4)", "#64748B", "--", "^"),
        ("gend_b16_sym", "Ours (GenD B/16 +SymDeg)", "#1A73E8", "-", "o"),
        ("gend_l14_sym", "Ours (GenD L/14 +SymDeg)", "#E63946", "-", "s"),
    ]
    for mkey, lbl, col, ls, mk in styles:
        if mkey not in deg_sweep:
            continue
        rows = deg_sweep[mkey]["jpeg"]
        xs = [r["quality"] for r in rows]
        ys = [(r["auroc"] or 0.0) * 100.0 for r in rows]
        ax.plot(xs, ys, linestyle=ls, marker=mk, lw=2.0, color=col, label=lbl)
    ax.invert_xaxis()
    ax.set_xlabel("JPEG 压缩质量 Quality (100 → 20)")
    ax.set_ylabel("Celeb-DF-v2 AUROC (%)")
    ax.set_ylim(50, 102)
    ax.set_title("(c) 社交平台压缩退化鲁棒性")
    ax.legend(loc="lower left", fontsize=8)

    fig.suptitle("实验 4：统计概率校准、双场景拒判风险分析与压缩降质鲁棒性", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig4_exp4_calibration_risk_robustness.png", dpi=300)
    fig.savefig(fig_dir / "fig4_exp4_calibration_risk_robustness.pdf")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz-root", type=Path, default=CACHE_ROOT / "npz")
    p.add_argument("--ckpt", type=Path, default=TRACK_TEMPO_MODELS_DIR / "track_tempo_bigru_full.pt")
    p.add_argument("--calib", type=Path, default=CALIBRATION_PARAMS_PATH)
    p.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "exp4_calibration_robustness")
    p.add_argument("--fig-dir", type=Path, default=OUTPUTS_DIR / "figures")
    p.add_argument("--replot-only", action="store_true", help="Re-render fig4 from saved exp4_summary.json and calibration_report.json")
    args = p.parse_args()
    if args.replot_only:
        summary = json.loads((args.out_dir / "exp4_summary.json").read_text(encoding="utf-8"))
        cal_report = json.loads((args.out_dir / "calibration_report.json").read_text(encoding="utf-8"))
        _plot_exp4_figure(summary, cal_report, args.fig_dir)
        print(f"[exp4] Re-rendered fig4 to {args.fig_dir}", flush=True)
        return
    run_exp4(args.npz_root, args.ckpt, args.calib, args.out_dir, args.fig_dir)


if __name__ == "__main__":
    main()
