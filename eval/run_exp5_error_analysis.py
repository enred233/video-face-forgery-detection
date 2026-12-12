"""Experiment 5: Honest error analysis & challenging-case diagnostic table/figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from data_tools.splits import parse_celebdf_relpath
from eval.plot_style import setup_plot_style
from src.calibration.calibrator import CalibrationParams, sigmoid_np
from src.config import CACHE_ROOT, CALIBRATION_PARAMS_PATH, OUTPUTS_DIR, TRACK_TEMPO_MODELS_DIR
from src.models.track_tempo import TrackTempoNet
from train.train_track_tempo import _load_track_from_npz


@torch.inference_mode()
def run_exp5_error_analysis(
    npz_root: Path,
    ckpt_path: Path,
    calib_path: Path,
    out_dir: Path,
    fig_dir: Path,
) -> dict[str, Any]:
    setup_plot_style()
    calib = CalibrationParams.load(calib_path)
    tau_high, _ = calib.get_thresholds("balanced_5pct")
    model, _ = TrackTempoNet.load_checkpoint(ckpt_path, map_location="cpu")
    model.eval()

    records = json.loads((npz_root / "track_index.json").read_text(encoding="utf-8"))
    diagnostics: list[dict[str, Any]] = []

    for r in records:
        ds, sp = r["dataset"], r["split"]
        if not ((ds == "ffpp" and sp == "test") or (ds == "celebdf" and sp == "test518")):
            continue
        npz_p = npz_root / r["track_npz"]
        if not npz_p.is_file():
            continue
        with np.load(npz_p, allow_pickle=False) as d:
            tids = [int(x) for x in d["track_ids"]]
        if not tids:
            continue
        trk = _load_track_from_npz(npz_p, tids[0])
        is_fg = float(trk["is_fg"].mean()) >= 0.5
        if ds == "ffpp":
            y_true = 1 if (r["method"] != "original" and is_fg) else 0
            method = r["method"]
        else:
            y_true = int(r["celeb_label"])
            method = "CelebDF_fake" if y_true == 1 else "CelebDF_real"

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
        k = max(1, int(np.ceil(0.20 * len(probs))))
        score = float(np.sort(probs)[-k:].mean())
        q_mean = trk["q_t"].mean(axis=0)
        err = abs(y_true - score)
        pred = 1 if score >= tau_high else 0
        diagnostics.append({
            "dataset": ds,
            "method": method,
            "video_id": r["video_id"],
            "y_true": y_true,
            "pred": pred,
            "score": round(score, 4),
            "error": round(err, 4),
            "min_side_px": round(float(trk["min_sides"].min()), 1),
            "sharpness": round(float(q_mean[2]), 3),
            "yaw_asym": round(float(q_mean[3]), 3),
            "is_misclassified": pred != y_true,
        })

    # Breakdown by method/category
    by_cat: dict[str, dict[str, Any]] = {}
    for row in diagnostics:
        c = by_cat.setdefault(row["method"], {"n": 0, "errors": 0, "fp": 0, "fn": 0, "mean_score": []})
        c["n"] += 1
        c["mean_score"].append(row["score"])
        if row["is_misclassified"]:
            c["errors"] += 1
            if row["y_true"] == 0:
                c["fp"] += 1
            else:
                c["fn"] += 1
    for c in by_cat.values():
        c["error_rate_pct"] = round(100.0 * c["errors"] / max(c["n"], 1), 2)
        c["mean_score"] = round(float(np.mean(c["mean_score"])), 4)

    # Top hardest errors (false negatives & false positives)
    hard_fn = sorted([d for d in diagnostics if d["y_true"] == 1], key=lambda x: x["score"])[:8]
    hard_fp = sorted([d for d in diagnostics if d["y_true"] == 0], key=lambda x: -x["score"])[:8]

    summary = {
        "by_category": by_cat,
        "hardest_false_negatives": hard_fn,
        "hardest_false_positives": hard_fp,
        "total_evaluated": len(diagnostics),
        "total_misclassified": sum(1 for d in diagnostics if d["is_misclassified"]),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "error_analysis.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plot Figure 5: Error rate by manipulation method & quality scatter of errors
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))
    cats = list(by_cat.keys())
    err_rates = [by_cat[k]["error_rate_pct"] for k in cats]
    cols = ["#E63946" if by_cat[k]["fn"] >= by_cat[k]["fp"] else "#3B82F6" for k in cats]
    ax1.bar(range(len(cats)), err_rates, color=cols, edgecolor="#1E293B", linewidth=0.6)
    ax1.set_xticks(range(len(cats)))
    ax1.set_xticklabels(cats, rotation=22, ha="right", fontsize=9)
    ax1.set_ylabel("误判率 Error Rate (%)")
    ax1.set_title("(a) 各类伪造方法与跨库测试集误差分布")
    for i, er in enumerate(err_rates):
        ax1.text(i, er + 0.4, f"{er:.1f}%", ha="center", fontsize=8.5)

    correct = [d for d in diagnostics if not d["is_misclassified"]]
    wrong = [d for d in diagnostics if d["is_misclassified"]]
    ax2.scatter(
        [d["yaw_asym"] for d in correct],
        [d["sharpness"] for d in correct],
        c="#94A3B8",
        alpha=0.35,
        s=18,
        label=f"正确样本 ({len(correct)})",
    )
    ax2.scatter(
        [d["yaw_asym"] for d in wrong],
        [d["sharpness"] for d in wrong],
        c="#E63946",
        alpha=0.85,
        s=36,
        marker="x",
        label=f"高难度误判样本 ({len(wrong)})",
    )
    ax2.set_xlabel("人脸偏航不对称度 Yaw Asymmetry (越大越侧脸)")
    ax2.set_ylabel("对齐人脸清晰度 Laplacian Sharpness")
    ax2.set_title("(b) 误判样本画质与姿态边界分布")
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("实验 5：高难度测试样本误差归因与边界分析", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig5_exp5_error_analysis.png", dpi=300)
    fig.savefig(fig_dir / "fig5_exp5_error_analysis.pdf")
    plt.close(fig)
    print(f"[exp5] Saved error analysis & fig5 to {out_dir}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz-root", type=Path, default=CACHE_ROOT / "npz")
    p.add_argument("--ckpt", type=Path, default=TRACK_TEMPO_MODELS_DIR / "track_tempo_bigru_full.pt")
    p.add_argument("--calib", type=Path, default=CALIBRATION_PARAMS_PATH)
    p.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "exp5_ood_error_analysis")
    p.add_argument("--fig-dir", type=Path, default=OUTPUTS_DIR / "figures")
    args = p.parse_args()
    run_exp5_error_analysis(args.npz_root, args.ckpt, args.calib, args.out_dir, args.fig_dir)


if __name__ == "__main__":
    main()
