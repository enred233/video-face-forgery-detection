"""Experiment 3: Targeted portrait 4-quadrant evaluation (DFD test10 & Celeb-DF-v2 cross-interview)."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score

from data_tools.splits import DFD_TEST_ACTORS, parse_celebdf_relpath, parse_dfd_filename
from eval.metrics_utils import bootstrap_ci, bootstrap_macro_f1, compute_tpr_at_fpr
from eval.plot_style import setup_plot_style
from src.calibration.calibrator import CalibrationParams, sigmoid_np, softmax_binary_fake_prob, top_k_mean_prob
from src.config import CACHE_ROOT, CALIBRATION_PARAMS_PATH, OUTPUTS_DIR, TRACK_TEMPO_MODELS_DIR
from src.models.track_tempo import TrackTempoNet
from src.perception.arcface import compute_identity_signals
from train.train_track_tempo import _load_track_from_npz

QUAD_LABELS = ("Q1_本人真", "Q2_本人侵权假", "Q3_无关真", "Q4_非目标假")


def _build_cross_eval_pairs(npz_root: Path) -> dict[str, list[dict[str, Any]]]:
    """Build strict cross-scene (DFD 10 unseen actors) & cross-interview (Celeb-DF-v2) 4-quadrant pairs."""
    records = json.loads((npz_root / "track_index.json").read_text(encoding="utf-8"))

    # 1. DFD held-out 10 test actors (19..28)
    dfd_items, dfd_refs = [], defaultdict(list)
    # 2. Celeb-DF-v2 test518 + ref_only Celeb-real
    celeb_test, celeb_refs = [], defaultdict(list)

    for r in records:
        npz_p = npz_root / r["track_npz"]
        if not npz_p.is_file():
            continue
        with np.load(npz_p, allow_pickle=False) as d:
            tids = [int(x) for x in d["track_ids"]]
        if not tids:
            continue
        main_tid = tids[0]

        if r["dataset"] == "dfd" and r["split"] == "test":
            info = parse_dfd_filename(r["clip"])
            if info["target_portrait_actor"] not in DFD_TEST_ACTORS:
                continue
            it = {
                "npz_path": npz_p,
                "tid": main_tid,
                "clip": r["clip"],
                "is_fake": bool(info["is_fake"]),
                "target_actor": info["target_portrait_actor"],
                "scene": info["scene"],
            }
            dfd_items.append(it)
            if not info["is_fake"]:
                dfd_refs[info["target_portrait_actor"]].append(it)
        elif r["dataset"] == "celebdf":
            info = parse_celebdf_relpath(r["clip"])
            it = {
                "npz_path": npz_p,
                "tid": main_tid,
                "clip": r["clip"],
                "is_fake": bool(r["celeb_label"] == 1),
                "target_actor": info["target_portrait_actor"],
                "interview_id": info["interview_id"],
            }
            if r["split"] == "test518":
                celeb_test.append(it)
            if not it["is_fake"] and info["folder"] == "Celeb-real":
                celeb_refs[info["target_portrait_actor"]].append(it)

    def _pair_4q(items: list[dict], refs: dict[str, list[dict]], scene_key: str) -> list[dict[str, Any]]:
        actors = sorted(refs.keys())
        pairs = []
        for idx, it in enumerate(items):
            ta = it["target_actor"]
            q_sc = it[scene_key]
            # Positive target pair (different scene/interview)
            same_cands = [rf for rf in refs.get(ta, []) if rf[scene_key] != q_sc]
            if same_cands:
                rf = same_cands[0]
                gt_q = 1 if it["is_fake"] else 0  # Q2 (target fake) or Q1 (target real)
                pairs.append({"query": it, "ref": rf, "gt_quad": gt_q, "is_target": 1, "is_fake": int(it["is_fake"])})
            # Negative unrelated pair
            other_actors = [a for a in actors if a != ta]
            if other_actors:
                oa = other_actors[idx % len(other_actors)]
                rf = refs[oa][0]
                gt_q = 3 if it["is_fake"] else 2  # Q4 (non-target fake) or Q3 (unrelated real)
                pairs.append({"query": it, "ref": rf, "gt_quad": gt_q, "is_target": 0, "is_fake": int(it["is_fake"])})
        return pairs

    return {
        "dfd_test10": _pair_4q(dfd_items, dfd_refs, "scene"),
        "celebdf_cross_interview": _pair_4q(celeb_test, celeb_refs, "interview_id"),
    }


@torch.inference_mode()
def _evaluate_pairs_suite(pairs: list[dict], model: TrackTempoNet, calib: CalibrationParams) -> dict[str, Any]:
    gt_quad = []
    # 4 methods: id_only, forgery_only, rule_and_060, ours_supervised
    pred_quad = {"id_only": [], "forgery_only": [], "rule_and_060": [], "ours_supervised": []}
    # Binary alert (Q2=1 vs others=0) continuous scores for TPR@FPR & AUROC
    alert_true = []
    alert_scores = {"id_only": [], "forgery_only": [], "rule_and_060": [], "ours_supervised": []}
    # Also evaluate general no-ref mode (has_ref=0) binary forgery AUROC on same queries
    noref_true, noref_scores = [], []

    # Track per-pair continuous ours_id_p and ours_fake_p for tau_id sensitivity sweep
    ours_id_probs: list[float] = []
    ours_fake_probs: list[float] = []

    tau_high, _ = calib.get_thresholds("balanced_5pct")

    for p in pairs:
        q_trk = _load_track_from_npz(p["query"]["npz_path"], p["query"]["tid"])
        r_trk = _load_track_from_npz(p["ref"]["npz_path"], p["ref"]["tid"])
        e_seq = q_trk.get("e_t", np.repeat(q_trk["e_mean"][None, :], len(q_trk["z_cls"]), axis=0))
        id_feats = compute_identity_signals(e_seq, r_trk["e_mean"][None, :])

        # Static GenD forgery score
        raw_fake_p = float(softmax_binary_fake_prob(q_trk["logits_bin"]).mean())
        id_cos_mean = float(id_feats[:, 0].mean())

        # Supervised TrackTempoNet (has_ref=1)
        out = model(
            torch.from_numpy(q_trk["z_cls"][None, ...]),
            torch.from_numpy(q_trk["logits_bin"][None, ...]),
            torch.from_numpy(q_trk["logits_type"][None, ...]),
            torch.from_numpy(q_trk["q_t"][None, ...]),
            torch.from_numpy(id_feats[None, ...]),
        )
        cal_p = np.asarray(sigmoid_np(out["frame_logits"][0].numpy() / max(calib.temp_fake, 1e-4)), dtype=np.float32)
        ours_fake_p = top_k_mean_prob(cal_p, top_ratio=0.20)
        ours_id_p = float(sigmoid_np(float(out["id_match_logit"][0].item()) / max(calib.temp_id, 1e-4)))

        # Also run has_ref=0 (general multi-face mode)
        out_noref = model(
            torch.from_numpy(q_trk["z_cls"][None, ...]),
            torch.from_numpy(q_trk["logits_bin"][None, ...]),
            torch.from_numpy(q_trk["logits_type"][None, ...]),
            torch.from_numpy(q_trk["q_t"][None, ...]),
            torch.from_numpy(id_feats[None, ...]),
            force_ref_drop=True,
        )
        nr_p = np.asarray(sigmoid_np(out_noref["frame_logits"][0].numpy() / max(calib.temp_fake, 1e-4)), dtype=np.float32)
        noref_true.append(p["is_fake"])
        noref_scores.append(top_k_mean_prob(nr_p, top_ratio=0.20))

        gt_quad.append(p["gt_quad"])
        is_q2 = int(p["gt_quad"] == 1)
        alert_true.append(is_q2)

        def _quad(t_flag: bool, f_flag: bool) -> int:
            if t_flag and not f_flag:
                return 0
            if t_flag and f_flag:
                return 1
            if not t_flag and not f_flag:
                return 2
            return 3

        # 1. Identity only (cannot detect forgery -> assumes real unless >0.5?)
        pred_quad["id_only"].append(_quad(id_cos_mean >= 0.60, False))
        alert_scores["id_only"].append(0.5 * (id_cos_mean + 1.0))

        # 2. Forgery only (no identity filter -> triggers on all fakes as target alerts)
        pred_quad["forgery_only"].append(_quad(True, raw_fake_p >= 0.50))
        alert_scores["forgery_only"].append(raw_fake_p)

        # 3. Naive rule AND concatenation (ArcFace > 0.6 & GenD > 0.5)
        pred_quad["rule_and_060"].append(_quad(id_cos_mean >= 0.60, raw_fake_p >= 0.50))
        alert_scores["rule_and_060"].append(min(max((id_cos_mean + 1.0) * 0.5, 0.0), raw_fake_p))

        # 4. TrackTempoNet supervised fusion
        pred_quad["ours_supervised"].append(_quad(ours_id_p >= calib.tau_id_match, ours_fake_p >= tau_high))
        alert_scores["ours_supervised"].append(ours_id_p * ours_fake_p)
        ours_id_probs.append(ours_id_p)
        ours_fake_probs.append(ours_fake_p)

    yt_q = np.asarray(gt_quad, dtype=np.int32)
    yt_a = np.asarray(alert_true, dtype=np.int32)

    methods_summary = {}
    for mname in ("id_only", "forgery_only", "rule_and_060", "ours_supervised"):
        yp = np.asarray(pred_quad[mname], dtype=np.int32)
        ys = np.asarray(alert_scores[mname], dtype=np.float64)
        cm = confusion_matrix(yt_q, yp, labels=[0, 1, 2, 3]).tolist()
        macro_f1 = bootstrap_macro_f1(yt_q, yp, n_boot=1000, seed=42)
        auc_ci = bootstrap_ci(yt_a, ys, roc_auc_score, n_boot=1000, seed=42) if len(np.unique(yt_a)) > 1 else {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
        tpr1 = bootstrap_ci(yt_a, ys, lambda t, s: compute_tpr_at_fpr(t, s, 0.01), n_boot=1000, seed=42)
        tpr5 = bootstrap_ci(yt_a, ys, lambda t, s: compute_tpr_at_fpr(t, s, 0.05), n_boot=1000, seed=42)
        methods_summary[mname] = {
            "macro_f1": macro_f1,
            "q2_alert_auroc": auc_ci,
            "tpr_at_fpr_1pct": tpr1,
            "tpr_at_fpr_5pct": tpr5,
            "confusion_matrix": cm,
        }

    # tau_id sensitivity sweep clarifying Q2 target recall vs Q4->Q2 non-target false alarm trade-off
    id_arr = np.asarray(ours_id_probs, dtype=np.float64)
    fk_arr = np.asarray(ours_fake_probs, dtype=np.float64)
    tau_id_sweep: list[dict[str, float | int]] = []
    for cand_tau in (0.25, 0.32, 0.40, 0.50, 0.60, 0.70):
        t_fl = id_arr >= cand_tau
        f_fl = fk_arr >= tau_high
        yp_c = np.where(t_fl & (~f_fl), 0, np.where(t_fl & f_fl, 1, np.where((~t_fl) & (~f_fl), 2, 3)))
        cm_c = confusion_matrix(yt_q, yp_c, labels=[0, 1, 2, 3])
        from sklearn.metrics import f1_score as _sk_f1

        mf1_c = float(_sk_f1(yt_q, yp_c, average="macro", zero_division=0))
        q2_tot = int(cm_c[1].sum())
        q4_tot = int(cm_c[3].sum())
        tau_id_sweep.append({
            "tau_id": cand_tau,
            "macro_f1_pct": round(mf1_c * 100.0, 2),
            "q2_target_recall_pct": round(100.0 * cm_c[1, 1] / max(q2_tot, 1), 2),
            "q4_to_q2_fp_count": int(cm_c[3, 1]),
            "q4_total": q4_tot,
            "q4_to_q2_fp_rate_pct": round(100.0 * cm_c[3, 1] / max(q4_tot, 1), 2),
        })

    noref_auroc = float(roc_auc_score(noref_true, noref_scores)) if len(set(noref_true)) > 1 else 0.0
    return {
        "n_pairs": len(pairs),
        "methods": methods_summary,
        "general_mode_has_ref_0_auroc": round(noref_auroc, 5),
        "tau_id_sensitivity_sweep": tau_id_sweep,
    }


def run_exp3(npz_root: Path, ckpt_path: Path, calib_path: Path, out_dir: Path, fig_dir: Path) -> dict[str, Any]:
    setup_plot_style()
    calib = CalibrationParams.load(calib_path)
    model, _ = TrackTempoNet.load_checkpoint(ckpt_path, map_location="cpu")
    model.eval()

    suites = _build_cross_eval_pairs(npz_root)
    report = {
        "quad_labels": list(QUAD_LABELS),
        "suites": {
            sname: _evaluate_pairs_suite(spairs, model, calib)
            for sname, spairs in suites.items()
            if spairs
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "exp3_quadrant_results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plot Figure 3: Left = Confusion Matrix of Ours on Celeb-DF-v2 Cross-Interview (or DFD), Right = Macro-F1 & TPR@FPR comparison
    _plot_exp3_figure(report, fig_dir)
    print(f"[exp3] Saved quadrant results & fig3 to {out_dir}", flush=True)
    return report


def _plot_exp3_figure(report: dict[str, Any], fig_dir: Path) -> None:
    setup_plot_style()
    main_key = "celebdf_cross_interview" if "celebdf_cross_interview" in report["suites"] else next(iter(report["suites"]))
    main_suite = report["suites"][main_key]
    cm = np.asarray(main_suite["methods"]["ours_supervised"]["confusion_matrix"], dtype=np.float64)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    im = ax1.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    ax1.set_xticks(range(4))
    ax1.set_yticks(range(4))
    ax1.set_xticklabels(QUAD_LABELS, rotation=18, ha="right", fontsize=9)
    ax1.set_yticklabels(QUAD_LABELS, fontsize=9)
    ax1.set_xlabel("系统预测状态")
    ax1.set_ylabel("真实业务四象限")
    ax1.set_title(f"(a) 本系统四象限混淆矩阵 ({main_key})")
    for i in range(4):
        for j in range(4):
            val = cm_norm[i, j]
            cnt = int(cm[i, j])
            ax1.text(j, i, f"{val:.1f}%\n({cnt})", ha="center", va="center", color="white" if val > 55 else "#0F172A", fontsize=8.5)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    m_order = ["id_only", "forgery_only", "rule_and_060", "ours_supervised"]
    m_names = ["仅身份\n(ArcFace)", "仅伪造\n(GenD)", "硬规则拼接\n(Cos>0.6 & P>0.5)", "本系统有监督融合\n(TrackTempoNet)"]
    macro_f1s = [main_suite["methods"][m]["macro_f1"]["mean"] * 100.0 for m in m_order]
    tpr5s = [main_suite["methods"][m]["tpr_at_fpr_5pct"]["mean"] * 100.0 for m in m_order]
    tpr1s = [main_suite["methods"][m]["tpr_at_fpr_1pct"]["mean"] * 100.0 for m in m_order]

    xp = np.arange(len(m_order))
    w = 0.26
    ax2.bar(xp - w, macro_f1s, width=w, label="四象限 Macro-F1 (%)", color="#2563EB")
    ax2.bar(xp, tpr5s, width=w, label="TPR @ FPR=5% (%)", color="#E63946")
    ax2.bar(xp + w, tpr1s, width=w, label="TPR @ FPR=1% (%)", color="#F59E0B")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(m_names, fontsize=9)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("得分 (%)")
    ax2.set_title(f"(b) 端到端肖像维权四象限对比 ({main_key})")
    ax2.legend(loc="upper left", fontsize=8.5)
    for xi in range(len(m_order)):
        ax2.text(xi - w, macro_f1s[xi] + 1.2, f"{macro_f1s[xi]:.1f}", ha="center", fontsize=8)
        ax2.text(xi, tpr5s[xi] + 1.2, f"{tpr5s[xi]:.1f}", ha="center", fontsize=8)
        ax2.text(xi + w, tpr1s[xi] + 1.2, f"{tpr1s[xi]:.1f}", ha="center", fontsize=8)

    fig.suptitle("实验 3：定向肖像维权四象限端到端评测（跨场景/跨访谈独立参考集）", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig3_exp3_quadrant_confusion_roc.png", dpi=300)
    fig.savefig(fig_dir / "fig3_exp3_quadrant_confusion_roc.pdf")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz-root", type=Path, default=CACHE_ROOT / "npz")
    p.add_argument("--ckpt", type=Path, default=TRACK_TEMPO_MODELS_DIR / "track_tempo_bigru_full.pt")
    p.add_argument("--calib", type=Path, default=CALIBRATION_PARAMS_PATH)
    p.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "exp3_portrait_quadrant")
    p.add_argument("--fig-dir", type=Path, default=OUTPUTS_DIR / "figures")
    p.add_argument("--replot-only", action="store_true", help="Re-render fig3 from saved exp3_quadrant_results.json")
    args = p.parse_args()
    if args.replot_only:
        saved = json.loads((args.out_dir / "exp3_quadrant_results.json").read_text(encoding="utf-8"))
        _plot_exp3_figure(saved, args.fig_dir)
        print(f"[exp3] Re-rendered fig3 to {args.fig_dir}", flush=True)
        return
    run_exp3(args.npz_root, args.ckpt, args.calib, args.out_dir, args.fig_dir)


if __name__ == "__main__":
    main()
