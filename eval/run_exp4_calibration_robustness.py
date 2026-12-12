"""Experiment 4: Reliability Diagram (ECE), Risk-Coverage Abstain Curve, and Degradation Curves."""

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


@torch.inference_mode()
def compute_risk_coverage_on_test(npz_root: Path, ckpt_path: Path, calib: CalibrationParams) -> dict[str, Any]:
    """Evaluate selective classification Risk-Coverage & AURC on FF++ Test + FaceShifter."""
    model, _ = TrackTempoNet.load_checkpoint(ckpt_path, map_location="cpu")
    model.eval()
    records = json.loads((npz_root / "track_index.json").read_text(encoding="utf-8"))

    risks, confidences, min_sides = [], [], []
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
                    pred = 1 if p >= calib.tau_high_balanced_5pct else 0
                    risks.append(1.0 if pred != y else 0.0)
                    # Confidence combines quality gate, face size, and decision margin
                    margin = abs(float(p) - calib.tau_high_balanced_5pct)
                    size_w = float(np.clip((m - 32.0) / 32.0, 0.05, 1.0))
                    confidences.append(float(g) * size_w * (0.5 + margin))
                    min_sides.append(float(m))

    r_arr = np.asarray(risks, dtype=np.float64)
    c_arr = np.asarray(confidences, dtype=np.float64)
    ms_arr = np.asarray(min_sides, dtype=np.float64)

    aurc, cov, cum_risk = compute_aurc(r_arr, c_arr)
    # Risk at full coverage vs risk after abstaining <48px faces
    keep_48 = ms_arr >= 48.0
    risk_full = float(r_arr.mean()) if len(r_arr) else 0.0
    risk_abstain48 = float(r_arr[keep_48].mean()) if keep_48.any() else risk_full
    cov_abstain48 = float(keep_48.mean()) if len(ms_arr) else 1.0

    # Downsample curve to 40 points for JSON readability
    idx_sub = np.linspace(0, max(len(cov) - 1, 0), min(40, len(cov)), dtype=int) if len(cov) else np.array([], dtype=int)
    return {
        "aurc": round(aurc, 5),
        "risk_full_coverage": round(risk_full, 5),
        "risk_after_48px_abstain": round(risk_abstain48, 5),
        "coverage_after_48px_abstain": round(cov_abstain48, 5),
        "curve_coverage": [round(float(cov[i]), 4) for i in idx_sub],
        "curve_risk": [round(float(cum_risk[i]), 5) for i in idx_sub],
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

    # 3-panel scientific figure: (a) Reliability Diagram, (b) Risk-Coverage, (c) JPEG/Blur Degradation
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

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
    ax.legend(loc="upper left", fontsize=8.5)

    # Panel (b): Risk-Coverage curve
    ax = axes[1]
    ax.plot(rc_data["curve_coverage"], rc_data["curve_risk"], color="#2563EB", lw=2.2, label=f"AURC = {rc_data['aurc']:.4f}")
    ax.scatter(
        [rc_data["coverage_after_48px_abstain"]],
        [rc_data["risk_after_48px_abstain"]],
        color="#E63946",
        s=65,
        zorder=5,
        label=f"<48px 拒判点 (Cov={rc_data['coverage_after_48px_abstain']:.2%})",
    )
    ax.set_xlabel("保留覆盖率 Coverage")
    ax.set_ylabel("选择性错误率 Selective Risk")
    ax.set_title("(b) 低画质三态拒判 Risk-Coverage 曲线")
    ax.legend(loc="upper left", fontsize=8.5)

    # Panel (c): JPEG + Blur degradation AUROC comparison
    ax = axes[2]
    styles = [
        ("b4_baseline0", "Baseline 0 (B4)", "#64748B", "--", "^"),
        ("gend_b16_sym", "Ours (GenD B/16 +SymDeg)", "#2563EB", "-", "o"),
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

    fig.suptitle("实验 4：统计概率校准、低质拒判与压缩降质鲁棒性分析", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig4_exp4_calibration_risk_robustness.png", dpi=300)
    fig.savefig(fig_dir / "fig4_exp4_calibration_risk_robustness.pdf")
    plt.close(fig)
    print(f"[exp4] Saved summary & fig4 to {out_dir}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz-root", type=Path, default=CACHE_ROOT / "npz")
    p.add_argument("--ckpt", type=Path, default=TRACK_TEMPO_MODELS_DIR / "track_tempo_bigru_full.pt")
    p.add_argument("--calib", type=Path, default=CALIBRATION_PARAMS_PATH)
    p.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "exp4_calibration_robustness")
    p.add_argument("--fig-dir", type=Path, default=OUTPUTS_DIR / "figures")
    args = p.parse_args()
    run_exp4(args.npz_root, args.ckpt, args.calib, args.out_dir, args.fig_dir)


if __name__ == "__main__":
    main()
