"""Experiment 1: Static backbone ablation, cross-dataset AUROC/EER, and 1000x Bootstrap 95% CI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from eval.metrics_utils import bootstrap_ci, compute_eer
from eval.plot_style import setup_plot_style
from src.config import OUTPUTS_DIR

VARIANT_LABELS = {
    "b4_baseline0": "Baseline 0 (B4)",
    "clip_b16_lp": "CLIP B/16 Linear Probe",
    "clip_b16_lora1": "CLIP B/16 LoRA (r=1)",
    "clip_b16_ln": "CLIP B/16 LN-Tuning",
    "gend_b16_nosym": "GenD-CLIP B/16 (w/o Sym-Deg)",
    "gend_b16_sym": "GenD-CLIP B/16 (+Sym-Deg, Ours)",
    "gend_l14_sym": "GenD-CLIP L/14 (+Sym-Deg, Ours)",
}

DATASETS = [
    ("ffpp_test", "FF++ Test (700)"),
    ("faceshifter_test", "FaceShifter (280)"),
    ("dfd_test10", "DFD Test-10 Actors"),
    ("celebdf_518", "Celeb-DF-v2 (518)"),
]


def run_exp1_report(exp1_json: Path, out_dir: Path, fig_dir: Path) -> dict:
    setup_plot_style()
    data = json.loads(exp1_json.read_text(encoding="utf-8"))
    preds = data["predictions"]
    variants = [v for v in VARIANT_LABELS if v in data["variants"]]

    table: dict[str, dict] = {}
    for v in variants:
        table[v] = {
            "label": VARIANT_LABELS[v],
            "pstats": data["variants"][v].get("pstats"),
            "benchmarks": {},
            "ffpp_by_method": data["variants"][v]["eval"].get("ffpp_by_method", {}),
        }
        for dkey, _ in DATASETS:
            recs = preds.get(f"{v}__{dkey}", [])
            if not recs:
                continue
            yt = np.array([r["label"] for r in recs], dtype=np.int32)
            ys = np.array([r["score"] for r in recs], dtype=np.float64)
            auc_ci = bootstrap_ci(yt, ys, roc_auc_score, n_boot=1000, seed=42)
            eer_ci = bootstrap_ci(yt, ys, compute_eer, n_boot=1000, seed=42)
            table[v]["benchmarks"][dkey] = {
                "auroc": auc_ci,
                "eer": eer_ci,
                "n": int(len(recs)),
            }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "exp1_bootstrap_summary.json").write_text(
        json.dumps(table, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Plot Figure 1: Grouped bar chart of video-level AUROC across 4 benchmarks with 95% CI
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    x = np.arange(len(DATASETS))
    width = 0.82 / max(len(variants), 1)
    colors = ["#64748B", "#94A3B8", "#CBD5E1", "#60A5FA", "#3B82F6", "#E63946", "#9B1C31"]

    for vi, v in enumerate(variants):
        means, err_lo, err_hi = [], [], []
        for dkey, _ in DATASETS:
            bm = table[v]["benchmarks"].get(dkey)
            if bm:
                m = bm["auroc"]["mean"] * 100.0
                lo = max(0.0, m - bm["auroc"]["ci_low"] * 100.0)
                hi = max(0.0, bm["auroc"]["ci_high"] * 100.0 - m)
            else:
                m, lo, hi = 0.0, 0.0, 0.0
            means.append(m)
            err_lo.append(lo)
            err_hi.append(hi)
        offset = (vi - (len(variants) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=[err_lo, err_hi],
            capsize=2.5,
            label=VARIANT_LABELS[v],
            color=colors[vi % len(colors)],
            edgecolor="#1E293B",
            linewidth=0.5,
        )
        if v in ("b4_baseline0", "gend_b16_sym", "gend_l14_sym"):
            for bar, val in zip(bars, means):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 1.1,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in DATASETS], fontsize=10.5)
    ax.set_ylabel("Video-level AUROC (%) ± 95% Bootstrap CI")
    ax.set_ylim(45, 106)
    ax.set_title("实验 1：静态鉴伪主干微调消融与跨库泛化性能对比 (FF++ / FaceShifter / DFD / Celeb-DF-v2)")
    ax.legend(loc="lower right", ncol=2, fontsize=8.5)
    fig.tight_layout()

    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig1_exp1_cross_dataset_ablation.png", dpi=300)
    fig.savefig(fig_dir / "fig1_exp1_cross_dataset_ablation.pdf")
    plt.close(fig)
    print(f"[exp1] Saved summary & fig1 to {out_dir} and {fig_dir}", flush=True)
    return table


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp1-json", type=Path, default=OUTPUTS_DIR / "exp1_static_backbone" / "exp1_results.json")
    p.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "exp1_static_backbone")
    p.add_argument("--fig-dir", type=Path, default=OUTPUTS_DIR / "figures")
    args = p.parse_args()
    run_exp1_report(args.exp1_json, args.out_dir, args.fig_dir)


if __name__ == "__main__":
    main()
