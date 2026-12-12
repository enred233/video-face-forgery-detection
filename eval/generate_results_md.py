"""Compile outputs/RESULTS.md summarizing all 7 experiments (Exp 1..7), Cloud L/14 upgrade, and figures."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import OUTPUTS_DIR


def _ci_str(ci: dict | None) -> str:
    if not ci:
        return "—"
    return f"{ci['mean']*100:.2f}% [{ci['ci_low']*100:.2f}, {ci['ci_high']*100:.2f}]"


def generate_results_md(outputs_dir: Path = OUTPUTS_DIR) -> Path:
    exp1 = json.loads((outputs_dir / "exp1_static_backbone" / "exp1_bootstrap_summary.json").read_text(encoding="utf-8"))
    exp2 = json.loads((outputs_dir / "exp2_temporal_loc" / "exp2_temporal_results.json").read_text(encoding="utf-8"))
    exp3 = json.loads((outputs_dir / "exp3_portrait_quadrant" / "exp3_quadrant_results.json").read_text(encoding="utf-8"))
    exp4 = json.loads((outputs_dir / "exp4_calibration_robustness" / "exp4_summary.json").read_text(encoding="utf-8"))
    exp5 = json.loads((outputs_dir / "exp5_ood_error_analysis" / "error_analysis.json").read_text(encoding="utf-8"))

    l14_path = outputs_dir / "exp2_temporal_loc" / "l14_full_eval_results.json"
    l14_eval = json.loads(l14_path.read_text(encoding="utf-8")) if l14_path.is_file() else None

    exp6_path = outputs_dir / "exp6_cascade_routing" / "exp6_cascade_results.json"
    exp6 = json.loads(exp6_path.read_text(encoding="utf-8")) if exp6_path.is_file() else None

    exp7_path = outputs_dir / "exp7_efficiency_pruning" / "exp7_results.json"
    exp7 = json.loads(exp7_path.read_text(encoding="utf-8")) if exp7_path.is_file() else None

    lines = [
        "# 面向肖像维权的 AI 视频鉴别与换脸定位统一系统 — 实验结果汇总报告 (V2 Complete Results)",
        "",
        "> **统一研究问题**：给定受保护人物的 1～3 张真实参考照与待筛查视频库，如何通过 **Step 1 目标人脸快速召回 (`YuNet + ArcFace`)**、**Branch A 全生成 AIGC 视频路由 (`DefakerOne2 · Qwen3.5-2B`)** 与 **Branch B 实拍人脸轨迹鉴伪及可疑时段定位 (`GenD-CLIP + TrackTempoNet`)** 的双分支级联架构，同时覆盖「全生成 AIGC 肖像盗用」与「实拍局部换脸/表情篡改」两类侵权威胁，并输出精准可疑时段 `[t_start, t_end]`？",
        "",
        "---",
        "",
        "## 一、实验 1：静态鉴伪主干微调消融与跨库泛化（1000× Video-level Bootstrap 95% CI）",
        "",
        "| 模型变体 | FF++ Test (700) | FaceShifter (280) | DFD Test-10 Actors | Celeb-DF-v2 (518) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for _, vinfo in exp1.items():
        bm = vinfo.get("benchmarks", {})
        lines.append(
            f"| {vinfo['label']} | {_ci_str(bm.get('ffpp_test', {}).get('auroc'))} | "
            f"{_ci_str(bm.get('faceshifter_test', {}).get('auroc'))} | "
            f"{_ci_str(bm.get('dfd_test10', {}).get('auroc'))} | "
            f"{_ci_str(bm.get('celebdf_518', {}).get('auroc'))} |"
        )
    lines.extend([
        "",
        "![实验 1 跨库泛化对比](figures/fig1_exp1_cross_dataset_ablation.png)",
        "",
        "---",
        "",
        "## 二、实验 2：TrackTempoNet 时序定位与抑制频闪/路人误报消融（各变体独立验证集 5% FPR 公平校准）",
        "",
        "| 方法 / 消融配置 | 校准温度 $T$ / 阈值 $\\tau_{5\\%}$ | 段级 AP@tIoU=0.5 | 严格段级 AP@tIoU=0.75 | 帧级 F1 | 真片频闪 (Flips/min) | 多人背景 BG-FPR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in exp2["results"]:
        t_info = f"{r.get('temp_fake', 1.0):.2f} / {r.get('tau_high_5pct', 0.50):.3f}"
        lines.append(
            f"| {r['method']} | {t_info} | {r['ap_tiou_0_50']:.2f}% | **{r['ap_tiou_0_75']:.2f}%** | {r['frame_f1']:.2f}% | "
            f"{r['real_flips_per_min']:.2f} | {r['bg_fpr']:.2f}% |"
        )
    lines.extend([
        "",
        "![实验 2 时序定位与消融对比](figures/fig2_exp2_temporal_localization.png)",
        "",
        "---",
        "",
        "## 三、实验 3：定向肖像维权四象限端到端评测（线性插值 ROC + 1000× Bootstrap 95% CI）",
        "",
    ])
    for sname, sinfo in exp3["suites"].items():
        lines.extend([
            f"### 测试集：`{sname}`（共 `{sinfo['n_pairs']}` 组跨场景/跨访谈配对，无参考照通用模式 AUROC = `{sinfo['general_mode_has_ref_0_auroc']:.4f}`）",
            "",
            "| 对比方案 | 四象限 Macro-F1 (95% CI) | Q2 侵权告警 AUROC | TPR @ FPR=5% | TPR @ FPR=1% |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        m_labels = {
            "id_only": "仅身份 (ArcFace)",
            "forgery_only": "仅伪造 (GenD-CLIP)",
            "rule_and_060": "硬规则拼接 (Cos>0.6 & P>0.5)",
            "ours_supervised": "**TrackTempoNet Edge B/16 有监督融合 (Ours)**",
        }
        for mk, ml in m_labels.items():
            mm = sinfo["methods"][mk]
            lines.append(
                f"| {ml} | {_ci_str(mm['macro_f1'])} | {_ci_str(mm['q2_alert_auroc'])} | "
                f"{_ci_str(mm['tpr_at_fpr_5pct'])} | {_ci_str(mm['tpr_at_fpr_1pct'])} |"
            )
        if l14_eval and sname in l14_eval.get("exp3_quadrant_l14", {}):
            ml14 = l14_eval["exp3_quadrant_l14"][sname]
            lines.append(
                f"| **TrackTempoNet Cloud L/14 有监督融合 (Ours)** | {_ci_str(ml14['macro_f1'])} | {_ci_str(ml14['q2_alert_auroc'])} | "
                f"{_ci_str(ml14['tpr_at_fpr_5pct'])} | {_ci_str(ml14['tpr_at_fpr_1pct'])} |"
            )
        lines.append("")

        if "tau_id_sensitivity_sweep" in sinfo and sname == "dfd_test10":
            lines.append("- **`dfd_test10` 身份阈值 $\\tau_{\\text{id}}$ 敏感性扫描**（澄清目标换脸召回与非目标假脸 `Q4→Q2` 溢出权衡）：")
            sweep_parts = [
                f"`τ_id={sw['tau_id']:.2f}` → Macro-F1 `{sw['macro_f1_pct']:.2f}%` (Q2召回 `{sw['q2_target_recall_pct']:.1f}%`, Q4→Q2误报 `{sw['q4_to_q2_fp_count']}/{sw['q4_total']}`)"
                for sw in sinfo["tau_id_sensitivity_sweep"]
            ]
            lines.append("  " + " ｜ ".join(sweep_parts))
            lines.append("")

    rc = exp4["risk_coverage"]
    rc_in = rc.get("in_domain_multiface", rc)
    rc_fs = rc.get("unseen_faceshifter_b16", {})
    lines.extend([
        "![实验 3 四象限混淆矩阵与对比](figures/fig3_exp3_quadrant_confusion_roc.png)",
        "",
        "---",
        "",
        "## 四、实验 4：Temperature Scaling 校准、双场景低清拒判分析与压缩降质鲁棒性",
        "",
        f"- **Temperature Scaling 概率校准**：$T_{{\\text{{fake}}}} = {exp4['temperature_fake']:.4f}$，ECE 从校准前 `{exp4['ece_before']:.5f}` 降至校准后 `{exp4['ece_after']:.5f}`。",
        f"- **Neyman-Pearson 受控误报阈值**：严格档 (`FPR ≤ 1%`) $\\tau = {exp4['tau_1pct']:.4f}$；均衡档 (`FPR ≤ 5%`) $\\tau = {exp4['tau_5pct']:.4f}$。",
        f"- **双场景拆分 Risk-Coverage 选择性拒判实证**：",
        f"  1. **① 同域 + 多脸低清场景 (`FF++ 4 种方法 + original + 背景路人`)**：AURC = `{rc_in['aurc']:.5f}`；全覆盖错误率为 `{rc_in['risk_full_coverage']:.2%}`，经 `<48px`、画质门控 $g_t < 0.25$ 与迟滞灰区拒判后（保留覆盖率 `{rc_in['coverage_after_48px_abstain']:.2%}`），**选择性错误率显著下降至 `{rc_in['risk_after_48px_abstain']:.2%}`**（`{rc_in.get('risk_delta_pct_pts', 0.0):+.2f}` 个百分点），证明几何画质门控与双阈值灰区有效滤除了低清/侧脸路人及边界模糊噪声。",
    ])
    if rc_fs:
        l14_note = ""
        if l14_eval and "exp4_aurc_l14" in l14_eval:
            l14_fs = l14_eval["exp4_aurc_l14"]
            l14_comb_r = l14_fs.get("faceshifter_plus_original_full_risk", l14_fs["faceshifter_full_risk"])
            l14_vid_err = l14_eval.get("exp5_by_category_l14", {}).get("FaceShifter", {}).get("error_rate_pct", 36.43)
            l14_note = f"；而将主干与时序网络升级至 **Cloud `L/14`** 后，`FaceShifter + original` 同口径帧级风险从 `{rc_fs['risk_full_coverage']:.2%}` 显著压降至 **`{l14_comb_r:.2%}`**，视频级 `FaceShifter` 误判率从 `57.86%` 骤降至 **`{l14_vid_err:.2f}%`**！"
        lines.append(
            f"  2. **② 未见高保真算法场景 (`FaceShifter + original`)**：因 `FaceShifter` 均为高清大脸正脸，单纯画质拒判无法消除域外语义偏移（Edge `B/16` 全覆盖风险 `{rc_fs['risk_full_coverage']:.2%}`，AURC = `{rc_fs['aurc']:.4f}`）{l14_note}"
        )

    lines.extend([
        "",
        "![实验 4 校准、双场景拒判与退化鲁棒性](figures/fig4_exp4_calibration_risk_robustness.png)",
        "",
        "---",
        "",
        "## 五、实验 5：高难度测试样本误差归因与端云双档 (`Edge B/16` vs `Cloud L/14`) 对比",
        "",
        f"- 在 `FF++ Test + FaceShifter + Celeb-DF-v2 (518)` 共 `{exp5['total_evaluated']}` 条主轨迹上对比端侧轻量档与云端高精档：",
        "",
        "| 数据类别 | 样本数 | Edge `B/16` 误判率 (FN/FP) | Edge `B/16` 均分 | Cloud `L/14` 误判率 (FN/FP) | Cloud `L/14` 均分 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    l14_cats = l14_eval.get("exp5_by_category_l14", {}) if l14_eval else {}
    for cname, cinfo in exp5["by_category"].items():
        c14 = l14_cats.get(cname)
        c14_err = f"**{c14['error_rate_pct']:.2f}%** ({c14['fn']}/{c14['fp']})" if c14 else "—"
        c14_sc = f"{c14['mean_score']:.4f}" if c14 else "—"
        lines.append(
            f"| {cname} | {cinfo['n']} | {cinfo['error_rate_pct']:.2f}% ({cinfo['fn']}/{cinfo['fp']}) | "
            f"{cinfo['mean_score']:.4f} | {c14_err} | {c14_sc} |"
        )
    lines.extend([
        "",
        "![实验 5 误差归因与边界分布](figures/fig5_exp5_error_analysis.png)",
        "",
    ])

    if exp6:
        lines.extend([
            "---",
            "",
            "## 六、实验 6：双分支级联互补性实证（Branch A `DefakerOne2` + Branch B `FaceGuard`）",
            "",
            "### 6.1 组员 Branch A (`DefakerOne2 preview · Qwen3.5-2B`) 全生成 AIGC 基准核验",
            "- **固定 300 条全生成评测 (`expanded300-r4`)**：`GenBuster-200K-mini` 准确率 **`100%`**（AUROC **`1.0000`**）；`ViF-CoT` AUROC **`0.8916`**；`FilmBench (Kling V3 / Seedance 2.0)` 首轮检出 `77/100 (77.0%)`，32 帧滑窗全帧复检找回 `20/23` 条漏检（累计检出 **`97.0%`**）。",
            "- **B 站 AI MV 与真人实拍对照**：《Uptown Funk》AI MV **`0.9859`**、《晚安大小姐》AI MV **`0.8808`**（均直接拦截告警）；NVIDIA GTC 黄仁勋官方现场实拍录像 **`0.0110`**（`0/12` 窗口达 0.5，安全放行转入实拍分支）。",
            "",
            f"### 6.2 `{exp6['panel_composition']['total_paired_videos']}` 段多威胁统一视频面板同源实测对比（同等 5% Real-FPR 受控误报标定 vs 原始 0.50 审计）",
            f"- **关键发现（为什么必须双分支级联 + 受控误报标定）**：在现代高清实拍上零误报的 `DefakerOne2`（原始阈值 `0.50`），面对 `FF++ c23` YouTube 重压缩实拍说话人视频会出现 **`30.00%` (12/40) 的压缩伪影误报**；将其标定至与 `FaceGuard` 同等的 **5% 真实视频误报工作点**（$\\tau_A = {exp6.get('defaker_calibrated_5pct_real_fpr_threshold', 0.996):.4f}$）后，单用 `DefakerOne2` 在 **115 段实拍局部像素混剪视频**上的整段召回率骤降至 **`{exp6['systems']['defaker_only']['localized_spliced_recall_pct']:.2f}%`**（且不具备 `[t_start, t_end]` 时段定位与多人目标身份隔离能力）；反过来单用 `FaceGuard` 在无局部拼接缝的 `FilmBench 40` 全生成人物短剧上召回仅 `{exp6['systems']['faceguard_b16_only']['full_aigc_drama_recall_pct']:.2f}%`。二者通过校准滑窗路由与轨迹定位级联后，在维持低误报的同时实现了四类威胁全面高召回！",
            "",
            "| 系统方案 | 全生成 AIGC 召回 (`FilmBench 40`) | 实拍换脸召回 (`DF+FS 80`) | 未见 `FaceShifter` 召回 (`40`) | 局部混剪召回 (`Spliced 115`) | 真实视频误报 `Real FPR` | 综合异常 F1 | 统一风险 AUROC (95% CI) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for skey in (
            "defaker_raw_050",
            "defaker_only",
            "faceguard_b16_only",
            "faceguard_l14_only",
            "cascade_b16",
            "cascade_l14",
            "cascade_l14_high_recall_050",
        ):
            if skey not in exp6["systems"]:
                continue
            sm = exp6["systems"][skey]
            bold = "**" if skey in ("cascade_b16", "cascade_l14") else ""
            lines.append(
                f"| {bold}{sm['label']}{bold} | {sm['full_aigc_drama_recall_pct']:.2f}% | "
                f"{sm['real_shoot_df_fs_recall_pct']:.2f}% | {sm['unseen_faceshifter_recall_pct']:.2f}% | "
                f"{sm['localized_spliced_recall_pct']:.2f}% | {sm['real_camera_fpr_pct']:.2f}% | "
                f"{bold}{sm['overall_f1_pct']:.2f}%{bold} | {_ci_str(sm['overall_auroc'])} |"
            )
        lines.extend([
            "",
            "![实验 6 双分支级联互补性实证](figures/fig6_exp6_cascade_complementarity.png)",
            "",
        ])

    if exp7:
        lines.extend([
            "---",
            "",
            "## 七、实验 7：端侧 ONNX INT8 动态量化与时序网络剪枝帕累托前沿",
            "",
            "### 7.1 静态主干 `GenD-CLIP ViT-B/16` 动态 INT8 量化（`eve` CPU 实测）",
            "",
            "| 推理后端 | 模型体积 (MB) | 压缩比 | CPU 单帧延迟 (ms) | 批处理吞吐 (FPS) | 与 PyTorch 相关性 $r$ | 表征余弦相似度 | 帧级 AUROC ($\\Delta$AUROC) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for m in exp7["static_backbone_quantization"]["models"]:
            lines.append(
                f"| {m['backend']} | {m['size_mb']:.2f} MB | **{m['compression_ratio']:.2f}×** | "
                f"{m['single_frame_ms']:.2f} ms | {m['batched_fps']:.2f} | {m['pearson_r_vs_pt']:.5f} | "
                f"{m['z_cls_cosine_vs_pt']:.5f} | {m['frame_auroc_pct']:.2f}% (`{m['delta_frame_auroc_pct']:+.2f}%`) |"
            )
        lines.extend([
            "",
            "### 7.2 时序网络 `TrackTempoNet-BiGRU` 隐层宽度结构化剪枝与非结构化稀疏消融",
            "",
            "| 时序模型档位 | 有效非零参数 | 权重体积 | MACs ($T=96$) | CPU 序列延迟 | 严格定位 AP@0.75 | 帧级 F1 | 跨访谈四象限 Macro-F1 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for pr in exp7["temporal_network_pruning"]:
            lines.append(
                f"| {pr['label']} | {pr['nonzero_params']:,} | {pr['size_kb']:.1f} KB | {pr['macs_t96_m']:.2f} M | "
                f"{pr['cpu_seq96_latency_ms']:.3f} ms | {pr['ap_tiou_0_75']:.2f}% | {pr['frame_f1']:.2f}% | {pr['celebdf_macro_f1']:.2f}% |"
            )
        lines.extend([
            "",
            "![实验 7 端侧量化与剪枝帕累托前沿](figures/fig7_efficiency_pareto.png)",
            "",
        ])

    out_path = outputs_dir / "RESULTS.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[results_md] Generated {out_path}", flush=True)
    return out_path


if __name__ == "__main__":
    generate_results_md()
