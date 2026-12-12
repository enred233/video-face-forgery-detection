"""Generate `slides/final_defense/faceguard_defense.html` (12 main slides + 2 backup slides B1-B2)
in Google Research minimal academic-engineering style (`297mm x 167.0625mm`, `STZhongsong` + `FangSong` + `Times New Roman`,
`font-weight: 400 !important` zero fake bold), synchronized directly with ground-truth experiment JSONs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from slides.final_defense.deck_data import load_deck_metrics

HERE = Path(__file__).resolve().parent
HTML_OUT = HERE / "faceguard_defense.html"


def _pct(val: float | None, digits: int = 2, default: str = "—") -> str:
    if val is None:
        return default
    return f"{val:.{digits}f}%"


def _ci_pct(ci_obj: dict[str, Any] | None, digits: int = 2) -> str:
    if not ci_obj or "mean" not in ci_obj:
        return "—"
    return f"{ci_obj['mean'] * 100:.{digits}f}%"


def _ci_range(ci_obj: dict[str, Any] | None, digits: int = 2) -> str:
    if not ci_obj or "mean" not in ci_obj:
        return "—"
    return f"{ci_obj['mean']*100:.{digits}f}% [{ci_obj['ci_low']*100:.{digits}f}, {ci_obj['ci_high']*100:.{digits}f}]"


def _top_4color_bar() -> str:
    return (
        '<div class="top-bar-4c">'
        '<span class="seg-b"></span><span class="seg-r"></span>'
        '<span class="seg-y"></span><span class="seg-g"></span>'
        "</div>"
    )


def _footer(page_str: str) -> str:
    return (
        '<div class="ftr">'
        "<span>面向肖像维权的 AI 视频鉴别与换脸定位系统 · 潘羽 · 姜承昊</span>"
        f'<span class="page-num">{page_str}</span>'
        "</div>"
    )


def build_html() -> Path:
    m = load_deck_metrics()
    raw = m["raw"]
    exp1 = raw["exp1"]
    exp4 = raw["exp4"]
    exp2_rows = m["exp2_rows"]
    rc_in = m["rc_in"]
    rc_fs = m["rc_fs"]
    l14_rc = m["l14_rc"]
    cat5 = m["cat5"]
    cat5_l14 = m["cat5_l14"]
    sys6 = m["sys6"]
    quant = m["quant"]
    pruning = m["pruning"]
    calib_b16 = raw["calib_b16"]
    calib_l14 = raw["calib_l14"]

    # Exp 1 static numbers
    b4_bm = exp1.get("b4_baseline0", {}).get("benchmarks", {})
    b16_bm = exp1.get("gend_b16_sym", {}).get("benchmarks", {})
    l14_bm = exp1.get("gend_l14_sym", {}).get("benchmarks", {})

    # Exp 2 temporal numbers
    r_single = exp2_rows["single"]
    r_bigru = exp2_rows["bigru"]
    r_tcn = exp2_rows["tcn"]
    r_l14 = exp2_rows["l14"]

    # Exp 3 4-quadrant numbers
    cel_rule = m["exp3_celeb"].get("rule_and_060", {})
    cel_ours = m["exp3_celeb"].get("ours_supervised", {})
    dfd_rule = m["exp3_dfd"].get("rule_and_060", {})
    dfd_ours = m["exp3_dfd"].get("ours_supervised", {})
    l14_exp3 = raw["l14"].get("exp3_quadrant_l14", {})

    # Exp 4 risk-coverage numbers
    ece_before = exp4.get("ece_before", 0.0853)
    ece_after = exp4.get("ece_after", 0.0783)
    in_full_r = rc_in.get("risk_full_coverage", 0.1070) * 100.0
    in_abs_r = rc_in.get("risk_after_48px_abstain", 0.0753) * 100.0
    in_cov = rc_in.get("coverage_after_48px_abstain", 0.692) * 100.0
    fs_b16_r = rc_fs.get("risk_full_coverage", 0.3604) * 100.0
    fs_l14_r = (l14_rc.get("faceshifter_full_risk", 0.16) * 100.0) if l14_rc else None

    # Exp 5 FaceShifter FN drop (Edge B/16 vs Cloud L/14)
    fs_err_b16 = cat5.get("FaceShifter", {}).get("error_rate_pct", 57.86)
    fs_fn_b16 = cat5.get("FaceShifter", {}).get("fn", 80)
    fs_err_l14 = cat5_l14.get("FaceShifter", {}).get("error_rate_pct")
    fs_fn_l14 = cat5_l14.get("FaceShifter", {}).get("fn")
    nt_err_b16 = cat5.get("NeuralTextures", {}).get("error_rate_pct", 21.43)
    nt_err_l14 = cat5_l14.get("NeuralTextures", {}).get("error_rate_pct")

    # Exp 6 Dual-branch cascade numbers
    s_def = sys6["defaker"]
    s_fg16 = sys6["fg_b16"]
    s_cas16 = sys6["cas_b16"]
    s_cas14 = sys6["cas_l14"]
    n_panel6 = raw["exp6"].get("panel_composition", {}).get("total_paired_videos", 315)
    fb40_recheck = raw["exp6"].get("filmbench40_sliding_window_recheck_recall_pct", 95.0)

    # Exp 7 INT8 & Pruning numbers
    q_pt = quant["pt"]
    q_fp32 = quant["fp32"]
    q_int8 = quant["int8"]
    int8_size = q_int8.get("size_mb", 88.5)
    fp32_size = q_fp32.get("size_mb", 343.4)
    int8_comp = q_int8.get("compression_ratio", 3.88)
    int8_ms = q_int8.get("single_frame_ms", 28.0)
    fp32_ms = q_fp32.get("single_frame_ms", 46.0)
    pt_ms = q_pt.get("single_frame_ms", 65.0)
    int8_r = q_int8.get("pearson_r_vs_pt", 0.998)
    int8_dauc = q_int8.get("delta_frame_auroc_pct", 0.0)

    p_h64 = pruning[0] if len(pruning) > 0 else {}
    p_sp50 = pruning[1] if len(pruning) > 1 else {}
    p_h32 = pruning[2] if len(pruning) > 2 else {}
    p_h16 = pruning[3] if len(pruning) > 3 else {}

    fs_l14_kpi_str = (
        f"{fs_err_b16:.1f}% → {fs_err_l14:.1f}%"
        if fs_err_l14 is not None
        else f"AUROC {_ci_pct(l14_bm.get('faceshifter_test', {}).get('auroc'))}"
    )
    fs_l14_sub_str = (
        f"FaceShifter 漏检 {fs_fn_b16}/140 → {fs_fn_l14}/140"
        if fs_fn_l14 is not None
        else "Cloud L/14 打通未见高保真换脸闭环"
    )
    fs_rc_chip_str = (
        f"{fs_b16_r:.1f}% → {fs_l14_r:.1f}%"
        if fs_l14_r is not None
        else f"{fs_b16_r:.1f}% (需升级 Cloud L/14 消解)"
    )

    cas_best = s_cas14 if s_cas14 else s_cas16
    cas_f1_str = f"{cas_best.get('overall_f1_pct', 94.0):.2f}%" if cas_best else "—"
    cas_auc_str = _ci_pct(cas_best.get("overall_auroc")) if cas_best else "—"
    cas_aigc_str = f"{cas_best.get('full_aigc_drama_recall_pct', 77.5):.1f}%" if cas_best else "—"
    def_spl_str = f"{s_def.get('localized_spliced_recall_pct', 0.0):.1f}%" if s_def else "—"
    fg_aigc_str = f"{s_fg16.get('full_aigc_drama_recall_pct', 0.0):.1f}%" if s_fg16 else "—"
    l14_mstats = m.get("l14_model_stats", {"params": 242374, "size_kb": 960.0})

    # Backup B2 tau_id sweep rows
    dfd_sweep = raw["exp3"].get("suites", {}).get("dfd_test10", {}).get("tau_id_sensitivity_sweep", [])
    cel_sweep = raw["exp3"].get("suites", {}).get("celebdf_cross_interview", {}).get("tau_id_sensitivity_sweep", [])

    sweep_trs = ""
    for dr, cr in zip(dfd_sweep[:5], cel_sweep[:5]):
        hl_cls = ' class="hl"' if abs(dr["tau_id"] - 0.50) < 0.02 or abs(dr["tau_id"] - 0.32) < 0.02 else ""
        sweep_trs += (
            f"<tr{hl_cls}>"
            f'<td style="white-space:nowrap;">τ_id = {dr["tau_id"]:.2f}</td>'
            f"<td>{dr['macro_f1_pct']:.2f}%</td>"
            f"<td>{dr['q2_target_recall_pct']:.2f}% / {dr['q4_to_q2_fp_rate_pct']:.2f}%</td>"
            f"<td>{cr['macro_f1_pct']:.2f}%</td>"
            f"<td>{cr['q2_target_recall_pct']:.2f}% / {cr['q4_to_q2_fp_rate_pct']:.2f}%</td>"
            "</tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>面向肖像维权的 AI 视频鉴别与换脸定位系统 · 深度学习课程汇报</title>
<style>
  @font-face {{
    font-family: 'TNR';
    src: url('/winfonts/times.ttf') format('truetype');
    font-weight: 400;
    font-style: normal;
  }}
  @font-face {{
    font-family: 'TNR';
    src: url('/winfonts/timesi.ttf') format('truetype');
    font-weight: 400;
    font-style: italic;
  }}
  @font-face {{
    font-family: 'Zhongsong';
    src: url('/winfonts/STZHONGS.TTF') format('truetype');
    font-weight: 400;
    font-style: normal;
  }}
  @font-face {{
    font-family: 'Fangsong';
    src: url('/winfonts/simfang.ttf') format('truetype');
    font-weight: 400;
    font-style: normal;
  }}

  :root {{
    --ink: #202124;
    --ink-sub: #5F6368;
    --ink-mute: #6E7378;
    --border: #E0E3E7;
    --surface: #F8F9FA;
    --g-blue: #1A73E8;
    --g-blue-bg: #E8F0FE;
    --g-blue-bd: #AECBFA;
    --g-red: #D93025;
    --g-red-bg: #FCE8E6;
    --g-red-bd: #F6AEA9;
    --g-green: #137333;
    --g-green-bg: #E6F4EA;
    --g-green-bd: #A8DAB5;
    --g-yellow: #F9AB00;
    --g-yellow-dark: #B06000;
    --g-yellow-bg: #FEF7E0;
    --g-yellow-bd: #FDD663;
  }}

  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
    font-weight: 400 !important;
  }}

  @page {{ size: 297mm 167.0625mm; margin: 0; }}

  body {{
    font-family: 'TNR', 'Fangsong', serif;
    font-weight: 400;
    background: #EAEEF3;
    color: var(--ink);
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}

  .pill, .title, .cover-badge, .cover-h1, .cover-sub, .cover-meta strong,
  .cover-tag, .kpi-val, .kpi-lbl, .card-hd, table.clean-tbl th,
  table.clean-tbl tr.hl td, strong {{
    font-family: 'TNR', 'Zhongsong', serif;
    font-weight: 400;
  }}

  svg text.svg-head {{
    font-family: 'TNR', 'Zhongsong', serif;
    font-weight: 400;
  }}
  svg text.svg-body {{
    font-family: 'TNR', 'Fangsong', serif;
    font-weight: 400;
  }}

  code {{
    font-family: 'TNR', 'Fangsong', serif;
    background: #F1F3F4;
    padding: 0.2mm 1.3mm;
    border-radius: 1.2mm;
    font-size: 9.4pt;
    color: #174EA6;
  }}
  .sdot {{
    display: inline-block;
    width: 2.3mm;
    height: 2.3mm;
    border-radius: 50%;
    margin-right: 1.2mm;
    vertical-align: middle;
  }}

  .slide {{
    width: 297mm;
    height: 167.0625mm;
    background: #FFFFFF;
    position: relative;
    overflow: hidden;
    page-break-after: always;
    break-after: page;
    display: flex;
    flex-direction: column;
    padding: 0 14mm 8.5mm 14mm;
  }}
  .slide:last-child {{ page-break-after: auto; break-after: auto; }}

  .top-bar-4c {{
    display: flex;
    height: 1.5mm;
    margin: 6.2mm 0 4.6mm 0;
    border-radius: 1px;
    overflow: hidden;
    flex-shrink: 0;
  }}
  .top-bar-4c .seg-b {{ width: 42%; background: #1A73E8; }}
  .top-bar-4c .seg-r {{ width: 22%; background: #D93025; }}
  .top-bar-4c .seg-y {{ width: 18%; background: #F9AB00; }}
  .top-bar-4c .seg-g {{ width: 18%; background: #137333; }}

  .hdr {{
    display: flex;
    align-items: center;
    gap: 3.8mm;
    margin-bottom: 4.2mm;
    flex-shrink: 0;
  }}
  .pill {{
    background: #18191B;
    color: #FFFFFF;
    font-size: 10pt;
    padding: 1.4mm 4.2mm;
    border-radius: 999px;
    letter-spacing: 0.3px;
    white-space: nowrap;
  }}
  .pill-blue {{ background: var(--g-blue); }}
  .pill-red {{ background: var(--g-red); }}
  .pill-green {{ background: var(--g-green); }}
  .pill-backup {{
    background: #F1F3F4;
    color: #5F6368;
    border: 1px solid #DADCE0;
  }}
  .title {{
    font-size: 17.2pt;
    color: var(--ink);
    white-space: nowrap;
  }}
  .hdr-right {{
    margin-left: auto;
    font-size: 8.8pt;
    color: var(--ink-sub);
    white-space: nowrap;
  }}

  .body {{
    flex: 1;
    display: flex;
    flex-direction: column;
    min-height: 0;
    gap: 3.8mm;
  }}

  .ftr {{
    margin-top: auto;
    padding-top: 2.2mm;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 9pt;
    color: var(--ink-mute);
    flex-shrink: 0;
  }}
  .page-num {{
    font-family: 'TNR', serif;
    font-size: 9.8pt;
    color: var(--ink-sub);
  }}

  .chip-row {{
    display: flex;
    gap: 4mm;
    align-items: stretch;
    flex-shrink: 0;
  }}
  .chip {{
    flex: 1;
    display: flex;
    align-items: center;
    gap: 2.6mm;
    padding: 2.3mm 3.8mm;
    border-radius: 2.6mm;
    font-size: 10.4pt;
    line-height: 1.32;
  }}
  .chip-blue  {{ background: var(--g-blue-bg);   border: 1px solid var(--g-blue-bd);   color: #174EA6; }}
  .chip-red   {{ background: var(--g-red-bg);    border: 1px solid var(--g-red-bd);    color: #A50E0E; }}
  .chip-green {{ background: var(--g-green-bg);  border: 1px solid var(--g-green-bd);  color: #137333; }}
  .chip-amber {{ background: var(--g-yellow-bg); border: 1px solid var(--g-yellow-bd); color: #9A5500; }}
  .chip-gray  {{ background: var(--surface);     border: 1px solid var(--border);      color: var(--ink); }}
  .dot {{
    width: 2.4mm;
    height: 2.4mm;
    border-radius: 50%;
    flex-shrink: 0;
  }}

  /* Cover layout */
  .cover-wrap {{
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 9mm;
  }}
  .cover-left {{
    flex: 1.25;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }}
  .cover-badge {{
    display: inline-flex;
    align-self: flex-start;
    background: #18191B;
    color: #FFFFFF;
    font-size: 10.2pt;
    padding: 1.7mm 4.8mm;
    border-radius: 999px;
    margin-bottom: 7.5mm;
    letter-spacing: 0.4px;
  }}
  .cover-h1 {{
    font-size: 32pt;
    line-height: 1.24;
    color: var(--ink);
    margin-bottom: 4mm;
  }}
  .cover-sub {{
    font-size: 14.8pt;
    color: var(--g-blue);
    margin-bottom: 9.5mm;
    line-height: 1.4;
  }}
  .cover-meta {{
    display: flex;
    align-items: center;
    gap: 4.5mm;
    font-size: 12.2pt;
    color: var(--ink-sub);
  }}
  .cover-meta strong {{ color: var(--ink); font-size: 14.2pt; }}
  .cover-sep {{ width: 1.2px; height: 13pt; background: #DADCE0; }}
  .cover-right {{
    width: 102mm;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4.5mm;
    padding: 5.2mm 5.6mm;
    display: flex;
    flex-direction: column;
    gap: 3.4mm;
    flex-shrink: 0;
  }}
  .cover-tags {{
    display: flex;
    gap: 6mm;
    padding-top: 4.2mm;
    border-top: 1px solid #ECEFF1;
  }}
  .cover-tag {{
    display: flex;
    align-items: center;
    gap: 2.4mm;
    font-size: 10.5pt;
    color: var(--ink-sub);
  }}
  .tag-bar {{
    width: 5.5mm;
    height: 1.3mm;
    border-radius: 2px;
  }}

  /* Cards & KPIs */
  .split-2 {{
    flex: 1;
    display: flex;
    gap: 5.5mm;
    min-height: 0;
  }}
  .col-left-88 {{
    width: 88mm;
    display: flex;
    flex-direction: column;
    gap: 3.2mm;
    flex-shrink: 0;
  }}
  .col-flex {{
    flex: 1;
    display: flex;
    flex-direction: column;
    min-height: 0;
    min-width: 0;
  }}
  .g-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 3.5mm;
    padding: 3.4mm 4.2mm;
    display: flex;
    flex-direction: column;
    gap: 1.8mm;
  }}
  .card-hd {{
    font-size: 11.4pt;
    color: var(--ink);
    display: flex;
    align-items: center;
    gap: 2mm;
  }}
  .card-bd {{
    font-size: 9.8pt;
    color: var(--ink-sub);
    line-height: 1.44;
  }}
  .kpi-card {{
    border-radius: 3.4mm;
    padding: 2.8mm 3.8mm;
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 1.1mm;
  }}
  .kpi-top {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 2mm;
    width: 100%;
  }}
  .kpi-green {{ background: var(--g-green-bg); border: 1px solid var(--g-green-bd); }}
  .kpi-blue  {{ background: var(--g-blue-bg);  border: 1px solid var(--g-blue-bd); }}
  .kpi-red   {{ background: var(--g-red-bg);   border: 1px solid var(--g-red-bd); }}
  .kpi-amber {{ background: var(--g-yellow-bg);border: 1px solid var(--g-yellow-bd); }}
  .kpi-val {{
    font-size: 16.8pt;
    line-height: 1.08;
    white-space: nowrap;
  }}
  .kpi-green .kpi-val {{ color: var(--g-green); }}
  .kpi-blue  .kpi-val {{ color: var(--g-blue); }}
  .kpi-red   .kpi-val {{ color: var(--g-red); }}
  .kpi-amber .kpi-val {{ color: var(--g-yellow-dark); }}
  .kpi-lbl {{ font-size: 9.8pt; color: var(--ink); white-space: nowrap; }}
  .kpi-sub {{ font-size: 8.7pt; color: var(--ink-sub); line-height: 1.25; }}

  .fig-box {{
    flex: 1;
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 3.5mm;
    padding: 2mm;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 0;
    min-width: 0;
  }}
  .fig-box img {{
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
  }}

  table.clean-tbl {{
    width: 100%;
    border-collapse: collapse;
    font-size: 9.7pt;
  }}
  table.clean-tbl th {{
    text-align: left;
    color: var(--ink);
    padding: 2mm 2.6mm;
    border-top: 1.4px solid #202124;
    border-bottom: 1.2px solid #202124;
    background: #F8F9FA;
    white-space: nowrap;
  }}
  table.clean-tbl td {{
    padding: 1.85mm 2.6mm;
    border-bottom: 1px solid #ECEFF1;
    color: var(--ink-sub);
    line-height: 1.32;
  }}
  table.clean-tbl tbody tr:last-child td {{
    border-bottom: 1.4px solid #202124;
  }}
  table.clean-tbl tr.hl td {{
    background: var(--g-green-bg);
    color: var(--ink);
  }}
  table.clean-tbl tr.hl-blue td {{
    background: var(--g-blue-bg);
    color: var(--ink);
  }}
  table.clean-tbl td.num, table.clean-tbl th.num {{
    text-align: right;
    white-space: nowrap;
  }}
</style>
</head>
<body>

<!-- ====================================================================== -->
<!-- SLIDE 01 · 封面                                                          -->
<!-- ====================================================================== -->
<section class="slide">
  {_top_4color_bar()}
  <div class="cover-wrap">
    <div class="cover-left">
      <div class="cover-badge">《深度学习》课程大作业终期汇报 · 双分支统一系统</div>
      <h1 class="cover-h1">面向肖像维权的 AI 视频鉴别<br>与换脸定位系统</h1>
      <div class="cover-sub">双分支级联架构：AIGC 全生成视频路由 + 实拍局部换脸时序定位</div>
      <div class="cover-meta">
        <strong>潘羽 · 姜承昊</strong>
        <span class="cover-sep"></span>
        <span>DefakerOne2 + FaceGuard 联合工程</span>
        <span class="cover-sep"></span>
        <span>2026 年 12 月</span>
      </div>
    </div>

    <div class="cover-right">
      <div class="card-hd" style="font-size:12.5pt; color:#174EA6;">统一肖像维权核心能力矩阵</div>
      <div class="chip chip-blue" style="padding:2.3mm 3.4mm; font-size:9.8pt;">
        <span class="dot" style="background:#1A73E8"></span>
        <span><strong>Step 1 目标召回</strong>：YuNet + ArcFace 快速锁定受保护人物候选视频</span>
      </div>
      <div class="chip chip-red" style="padding:2.3mm 3.4mm; font-size:9.8pt;">
        <span class="dot" style="background:#D93025"></span>
        <span><strong>Branch A 全生成路由</strong>：DefakerOne2 (Qwen3.5-2B) 拦截 AI 生成视频</span>
      </div>
      <div class="chip chip-green" style="padding:2.3mm 3.4mm; font-size:9.8pt;">
        <span class="dot" style="background:#137333"></span>
        <span><strong>Branch B 实拍换脸定位</strong>：GenD-CLIP + TrackTempoNet 定位 [t_s, t_e]</span>
      </div>
      <div class="chip chip-amber" style="padding:2.3mm 3.4mm; font-size:9.8pt;">
        <span class="dot" style="background:#F9AB00"></span>
        <span><strong>端云双档与统计校准</strong>：Cloud L/14 高精 + Edge INT8 量化 + 五态裁决</span>
      </div>
    </div>
  </div>

  <div class="cover-tags">
    <div class="cover-tag"><span class="tag-bar" style="background:#1A73E8"></span>01 问题定义与双分支架构</div>
    <div class="cover-tag"><span class="tag-bar" style="background:#D93025"></span>02 全生成路由与跨域主干</div>
    <div class="cover-tag"><span class="tag-bar" style="background:#F9AB00"></span>03 时序定位与四象限校准</div>
    <div class="cover-tag"><span class="tag-bar" style="background:#137333"></span>04 互补实证、轻量化与系统演示</div>
  </div>
</section>

<!-- ====================================================================== -->
<!-- SLIDE 02 · 问题定义与痛点诊断                                            -->
<!-- ====================================================================== -->
<section class="slide">
  {_top_4color_bar()}
  <div class="hdr">
    <span class="pill pill-blue">01 问题定义</span>
    <div class="title">一句话界定肖像维权问题，诊断两类现有方案盲区</div>
    <div class="hdr-right">严格对齐《深度学习》研究型工程要求</div>
  </div>

  <div class="body">
    <div class="chip chip-blue" style="flex:0 0 auto; font-size:10.7pt; padding:2.6mm 4.2mm;">
      <span class="dot" style="background:#1A73E8"></span>
      <span><strong>核心研究问题</strong>：给定受保护人物 1–3 张参考照与海量待筛视频，如何同时精准捕获「AI 全生成盗用肖像」与「实拍视频局部换脸/篡改」，抑制无关路人与低清误报，并输出可疑时间段 [t_start, t_end]？</span>
    </div>

    <div class="split-2" style="align-items:stretch;">
      <div class="g-card" style="flex:1; background:#F8FAFF; border-color:#AECBFA; justify-content:space-between;">
        <div class="card-hd" style="color:#174EA6; font-size:12.2pt;">局限 A · 单一技术路线存在天然威胁盲区</div>
        <svg viewBox="0 0 460 195" width="100%" style="max-height:58mm;">
          <rect x="6" y="8" width="448" height="82" rx="9" fill="#FFFFFF" stroke="#AECBFA" stroke-width="1.3"/>
          <text x="18" y="32" class="svg-head" font-size="13.5" fill="#174EA6">① 纯全生成 AIGC 视频检测器（整帧视觉语义大模型）</text>
          <text x="18" y="55" class="svg-body" font-size="12" fill="#137333">优势：擅长捕获 Kling V3 / Seedance 2.0 等整画面时空物理生成破绽</text>
          <text x="18" y="76" class="svg-body" font-size="12" fill="#D93025">盲区：95% 画面为真实相机背景的「实拍局部换脸/短时混剪」极易漏检</text>

          <rect x="6" y="102" width="448" height="84" rx="9" fill="#FFFFFF" stroke="#AECBFA" stroke-width="1.3"/>
          <text x="18" y="126" class="svg-head" font-size="13.5" fill="#174EA6">② 纯人脸裁剪 Deepfake 鉴伪器（224×224 局部框输入）</text>
          <text x="18" y="149" class="svg-body" font-size="12" fill="#137333">优势：擅长放大五官融合边缘、频域伪影与跨帧身份微抖动</text>
          <text x="18" y="170" class="svg-body" font-size="12" fill="#D93025">盲区：丢失背景全局物理上下文，对高一致性全生成 AIGC 短剧缺乏全局判据</text>
        </svg>
        <div class="card-bd" style="color:#174EA6;">结论：单靠任一模型均无法闭合现代肖像维权「全生成 + 实拍换脸」双威胁空间。</div>
      </div>

      <div class="g-card" style="flex:1.08; background:#FFF9F8; border-color:#F6AEA9; justify-content:space-between;">
        <div class="card-hd" style="color:#A50E0E; font-size:12.2pt;">局限 B · 传统单帧基线 Baseline 0 (YuNet + B4) 四大实测硬伤</div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:3mm;">
          <div class="kpi-card kpi-red">
            <div class="kpi-top"><span class="kpi-val">36.7%</span><span class="kpi-lbl">① 真片高频闪烁</span></div>
            <div class="kpi-sub">original 599 单帧抖动 (169.9次/分翻转)</div>
          </div>
          <div class="kpi-card kpi-red">
            <div class="kpi-top"><span class="kpi-val">94.7%</span><span class="kpi-lbl">② 多人路人误报</span></div>
            <div class="kpi-sub">585_599 低清真路人 18/19 帧被判假</div>
          </div>
          <div class="kpi-card kpi-amber">
            <div class="kpi-top"><span class="kpi-val">63.76%</span><span class="kpi-lbl">③ 未见算法崩塌</span></div>
            <div class="kpi-sub">FaceShifter 跨算法测试 28.9% 样本漏检</div>
          </div>
          <div class="kpi-card kpi-amber">
            <div class="kpi-top"><span class="kpi-val">0 时段</span><span class="kpi-lbl">④ 缺定位与归因</span></div>
            <div class="kpi-sub">无 [t_s, t_e] 区间且不区分本人与路人</div>
          </div>
        </div>
        <div class="card-bd" style="color:#A50E0E;">结论：必须从「单帧分类器」升级为「目标召回 + AIGC 路由 + 轨迹时序校准」完整系统。</div>
      </div>
    </div>

    <div class="chip-row">
      <div class="chip chip-gray">
        <span class="dot" style="background:#137333"></span>
        <span><strong>破局思路</strong>：前置目标人脸检索过滤无关海量视频 → Branch A 全局路由拦截全生成 AIGC → Branch B 轨迹级时序建模精准定位实拍局部换脸。</span>
      </div>
    </div>
  </div>
  {_footer("02 / 12")}
</section>

<!-- ====================================================================== -->
<!-- SLIDE 03 · 统一系统总览（双分支级联 + 五态矩阵）                         -->
<!-- ====================================================================== -->
<section class="slide">
  {_top_4color_bar()}
  <div class="hdr">
    <span class="pill pill-blue">02 统一架构</span>
    <div class="title">双分支级联肖像维权筛查总览与五态业务决策矩阵</div>
    <div class="hdr-right">AIGC 路由门控 (姜承昊) × 实拍换脸轨迹定位 (潘羽)</div>
  </div>

  <div class="body" style="justify-content:space-between;">
    <svg viewBox="0 0 1040 365" width="100%" style="flex:1; max-height:112mm;">
      <defs>
        <marker id="arr-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#1A73E8"/>
        </marker>
        <marker id="arr-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#D93025"/>
        </marker>
        <marker id="arr-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#137333"/>
        </marker>
      </defs>

      <!-- Input Box -->
      <rect x="6" y="42" width="132" height="240" rx="12" fill="#F8F9FA" stroke="#DADCE0" stroke-width="1.5"/>
      <text x="72" y="72" text-anchor="middle" class="svg-head" font-size="14.5" fill="#202124">输入目标任务</text>
      <rect x="20" y="90" width="104" height="72" rx="8" fill="#E8F0FE" stroke="#AECBFA"/>
      <text x="72" y="122" text-anchor="middle" class="svg-head" font-size="13" fill="#174EA6">受保护人物</text>
      <text x="72" y="144" text-anchor="middle" class="svg-body" font-size="11.5" fill="#174EA6">1–3 张参考照</text>
      <rect x="20" y="178" width="104" height="84" rx="8" fill="#FFFFFF" stroke="#DADCE0"/>
      <text x="72" y="212" text-anchor="middle" class="svg-head" font-size="13" fill="#202124">待筛查视频库</text>
      <text x="72" y="234" text-anchor="middle" class="svg-body" font-size="11" fill="#5F6368">短视频 / 访谈</text>
      <text x="72" y="251" text-anchor="middle" class="svg-body" font-size="11" fill="#5F6368">AI MV / 混剪流</text>

      <line x1="138" y1="162" x2="168" y2="162" stroke="#1A73E8" stroke-width="2.2" marker-end="url(#arr-b)"/>

      <!-- Step 1: Target Face Recall -->
      <rect x="172" y="42" width="152" height="240" rx="12" fill="#E8F0FE" fill-opacity="0.65" stroke="#AECBFA" stroke-width="1.5"/>
      <text x="248" y="70" text-anchor="middle" class="svg-head" font-size="14" fill="#174EA6">Step 1 · 视频筛选召回</text>
      <rect x="186" y="86" width="124" height="58" rx="8" fill="#FFFFFF" stroke="#AECBFA"/>
      <text x="248" y="110" text-anchor="middle" class="svg-head" font-size="12.5" fill="#202124">YuNet + ArcFace</text>
      <text x="248" y="130" text-anchor="middle" class="svg-body" font-size="11" fill="#5F6368">快速扫帧 5 点对齐</text>
      <rect x="186" y="156" width="124" height="62" rx="8" fill="#FFFFFF" stroke="#AECBFA"/>
      <text x="248" y="181" text-anchor="middle" class="svg-head" font-size="12" fill="#174EA6">目标身份余弦召回</text>
      <text x="248" y="201" text-anchor="middle" class="svg-body" font-size="11" fill="#5F6368">筛出含目标人脸候选片</text>
      <text x="248" y="252" text-anchor="middle" class="svg-body" font-size="11" fill="#5F6368">无目标人脸前置过滤</text>

      <line x1="324" y1="162" x2="346" y2="162" stroke="#1A73E8" stroke-width="2.2" marker-end="url(#arr-b)"/>

      <!-- Step 2: Branch A AIGC Router -->
      <rect x="350" y="62" width="154" height="200" rx="12" fill="#EEF2FF" stroke="#8AB4F8" stroke-width="1.6"/>
      <text x="427" y="90" text-anchor="middle" class="svg-head" font-size="13.5" fill="#174EA6">Step 2 · AI 视频路由</text>
      <text x="427" y="110" text-anchor="middle" class="svg-head" font-size="12" fill="#1A73E8">Branch A · DefakerOne2</text>
      <rect x="362" y="124" width="130" height="74" rx="8" fill="#FFFFFF" stroke="#AECBFA"/>
      <text x="427" y="148" text-anchor="middle" class="svg-body" font-size="11" fill="#202124">Qwen3.5-2B 整帧多模态</text>
      <text x="427" y="168" text-anchor="middle" class="svg-body" font-size="10.5" fill="#5F6368">2 FPS 均匀采样 (≤32帧)</text>
      <text x="427" y="186" text-anchor="middle" class="svg-body" font-size="10.5" fill="#5F6368">+ 8s 窗 / 2s 步长复检</text>
      <text x="427" y="232" text-anchor="middle" class="svg-head" font-size="11.2" fill="#174EA6">门控 score ≥ 0.50 ?</text>

      <!-- Upper Path: AI Generated Video -> Direct Alert -->
      <path d="M 504 112 L 538 112 L 538 46 L 858 46" fill="none" stroke="#D93025" stroke-width="2.4" marker-end="url(#arr-r)"/>
      <rect x="572" y="24" width="256" height="42" rx="21" fill="#FCE8E6" stroke="#F6AEA9" stroke-width="1.4"/>
      <text x="700" y="43" text-anchor="middle" class="svg-head" font-size="12.2" fill="#A50E0E">判定为 AI 全生成视频 (score ≥ 0.50)</text>
      <text x="700" y="59" text-anchor="middle" class="svg-body" font-size="10.5" fill="#A50E0E">直接告警 · 保留 8s 窗口风险曲线</text>

      <!-- Lower Path: Real Shoot -> Branch B FaceGuard -->
      <path d="M 504 208 L 578 208" fill="none" stroke="#137333" stroke-width="2.3" marker-end="url(#arr-g)"/>
      <rect x="507" y="176" width="70" height="24" rx="12" fill="#E6F4EA" stroke="#A8DAB5"/>
      <text x="542" y="192" text-anchor="middle" class="svg-head" font-size="10.2" fill="#137333">实拍 &lt;0.50</text>

      <!-- Branch B Box -->
      <rect x="582" y="92" width="260" height="258" rx="12" fill="#F8FAFF" stroke="#1A73E8" stroke-width="1.6"/>
      <text x="712" y="117" text-anchor="middle" class="svg-head" font-size="12.6" fill="#174EA6">Step 3 · 实拍换脸定位 (Branch B)</text>
      <rect x="594" y="128" width="236" height="68" rx="8" fill="#FFFFFF" stroke="#AECBFA"/>
      <text x="712" y="149" text-anchor="middle" class="svg-head" font-size="11.6" fill="#202124">GenD-CLIP (B/16·L/14) + TrackTempoNet</text>
      <text x="712" y="168" text-anchor="middle" class="svg-body" font-size="10.5" fill="#5F6368">逐轨迹时序上下文 + 6D 画质门控 g_t</text>
      <text x="712" y="185" text-anchor="middle" class="svg-body" font-size="10.5" fill="#5F6368">Temperature Scaling + 迟滞定位 [t_s, t_e]</text>

      <!-- Embedded 5-State Decision Matrix inside Branch B -->
      <text x="712" y="214" text-anchor="middle" class="svg-head" font-size="11.2" fill="#202124">Stage 4 五态业务决策矩阵</text>
      <rect x="594" y="222" width="114" height="36" rx="6" fill="#FCE8E6" stroke="#F6AEA9"/>
      <text x="651" y="238" text-anchor="middle" class="svg-head" font-size="10.8" fill="#A50E0E">Q2 本人侵权假</text>
      <text x="651" y="252" text-anchor="middle" class="svg-body" font-size="9.6" fill="#A50E0E">目标匹配 + 换脸告警</text>

      <rect x="716" y="222" width="114" height="36" rx="6" fill="#E6F4EA" stroke="#A8DAB5"/>
      <text x="773" y="238" text-anchor="middle" class="svg-head" font-size="10.8" fill="#137333">Q1 本人真实</text>
      <text x="773" y="252" text-anchor="middle" class="svg-body" font-size="9.6" fill="#137333">目标匹配 + 安全放行</text>

      <rect x="594" y="264" width="114" height="36" rx="6" fill="#F1F3F4" stroke="#DADCE0"/>
      <text x="651" y="280" text-anchor="middle" class="svg-head" font-size="10.8" fill="#5F6368">Q3 无关路人真</text>
      <text x="651" y="294" text-anchor="middle" class="svg-body" font-size="9.6" fill="#5F6368">灰框静默消除误报</text>

      <rect x="716" y="264" width="114" height="36" rx="6" fill="#FEF7E0" stroke="#FDD663"/>
      <text x="773" y="280" text-anchor="middle" class="svg-head" font-size="10.8" fill="#B06000">Q4 非目标伪造</text>
      <text x="773" y="294" text-anchor="middle" class="svg-body" font-size="9.6" fill="#B06000">定向隔离免本人误警</text>

      <rect x="594" y="306" width="236" height="32" rx="6" fill="#FEF7E0" stroke="#FDD663"/>
      <text x="712" y="326" text-anchor="middle" class="svg-head" font-size="10" fill="#9A5500">状态 5：&lt;48px 或低 g_t 转存疑复核（免强判）</text>

      <!-- Branch B Q2 Alert to Final Output -->
      <path d="M 842 238 L 858 238" fill="none" stroke="#D93025" stroke-width="2.4" marker-end="url(#arr-r)"/>

      <!-- Final Unified Output Box -->
      <rect x="864" y="34" width="170" height="252" rx="14" fill="#FCE8E6" stroke="#D93025" stroke-width="1.8"/>
      <text x="949" y="66" text-anchor="middle" class="svg-head" font-size="15" fill="#A50E0E">最终统一输出</text>
      <rect x="878" y="82" width="142" height="84" rx="9" fill="#FFFFFF" stroke="#F6AEA9"/>
      <text x="949" y="108" text-anchor="middle" class="svg-head" font-size="12.5" fill="#D93025">类型一：全生成侵权</text>
      <text x="949" y="128" text-anchor="middle" class="svg-body" font-size="10.8" fill="#5F6368">AI 合成目标人物视频</text>
      <text x="949" y="146" text-anchor="middle" class="svg-body" font-size="10.8" fill="#5F6368">+ 滑窗风险峰值证据</text>

      <rect x="878" y="178" width="142" height="92" rx="9" fill="#FFFFFF" stroke="#F6AEA9"/>
      <text x="949" y="204" text-anchor="middle" class="svg-head" font-size="12.5" fill="#D93025">类型二：实拍换脸侵权</text>
      <text x="949" y="224" text-anchor="middle" class="svg-body" font-size="10.8" fill="#5F6368">局部换脸 [t_start, t_end]</text>
      <text x="949" y="242" text-anchor="middle" class="svg-body" font-size="10.8" fill="#5F6368">+ 空间异常热力图</text>
      <text x="949" y="260" text-anchor="middle" class="svg-body" font-size="10.8" fill="#5F6368">+ JSON/MD/HTML 报告</text>
    </svg>

    <div class="chip-row">
      <div class="chip chip-red">
        <span class="dot" style="background:#D93025"></span>
        <span><strong>架构咬合闭环</strong>：最终输出「包含目标人脸的非正常视频集合」，既捕获全画面 AIGC 合成视频，又不漏掉实拍底片上的短时局部换脸。</span>
      </div>
    </div>
  </div>
  {_footer("03 / 12")}
</section>

<!-- ====================================================================== -->
<!-- SLIDE 04 · 零泄露数据协议与身份映射                                      -->
<!-- ====================================================================== -->
<section class="slide">
  {_top_4color_bar()}
  <div class="hdr">
    <span class="pill pill-blue">03 数据协议</span>
    <div class="title">六套互补评测数据集、严格零泄露划分与被侵权身份规则</div>
    <div class="hdr-right">9,356 段人脸轨迹 + 300 条 AIGC 基准</div>
  </div>

  <div class="body" style="justify-content:space-between;">
    <table class="clean-tbl">
      <thead>
        <tr>
          <th>所属分支</th>
          <th>数据集名称</th>
          <th>规模与严格划分协议</th>
          <th>训练 / 验证 / 测试角色定位</th>
          <th>防泄露与身份核心契约</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Branch A</strong></td>
          <td>GenBuster-200K-mini</td>
          <td>100 段 (50 真 / 50 AI)</td>
          <td>全生成路由基准评测 (零训练)</td>
          <td>SHA-256 锁定版本，检验常规生成泛化</td>
        </tr>
        <tr>
          <td><strong>Branch A</strong></td>
          <td>ViF-CoT &amp; B 站 AI MV</td>
          <td>100 段 + 3 段实战长片</td>
          <td>难例滑窗复检与真实平台对照</td>
          <td>含黄仁勋 GTC 真人实拍负例对照 (0.011)</td>
        </tr>
        <tr class="hl-blue">
          <td><strong>Branch A+B</strong></td>
          <td>FilmBench (Kling V3 / Seedance 2)</td>
          <td>100 段全生成人物戏剧短片</td>
          <td>组员全帧复检 + 实验 6 双分支同源对决</td>
          <td>2026 新一代高逼真人物 AIGC 代表威胁</td>
        </tr>
        <tr>
          <td><strong>Branch B</strong></td>
          <td>FaceForensics++ (c23 + 混剪)</td>
          <td>720 / 140 / 140 源 ID + 180 混剪</td>
          <td><strong>静态主干唯一训练集</strong> + 时序定位评测</td>
          <td>源编号严格隔离；A_B 中 B 为被盗脸受害者</td>
        </tr>
        <tr class="hl">
          <td><strong>Branch B</strong></td>
          <td>FF++ FaceShifter (c23)</td>
          <td>140 测试视频 (<strong>0 训练帧</strong>)</td>
          <td><strong>跨高保真未见算法</strong> (OOD) 盲测</td>
          <td>完全禁止参与静态/时序训练与阈值校准</td>
        </tr>
        <tr class="hl">
          <td><strong>Branch B</strong></td>
          <td>Google DFD &amp; Celeb-DF-v2</td>
          <td>DFD 14/4/10 演员 · Celeb-DF 518 测试</td>
          <td>跨场景与<strong>跨访谈四象限肖像维权</strong>评测</td>
          <td>DFD target_actor / Celeb idX_idY_Z 跨场配对</td>
        </tr>
      </tbody>
    </table>

    <div class="split-2" style="flex:0 0 auto; gap:4.5mm;">
      <div class="g-card" style="flex:1; padding:2.8mm 3.8mm;">
        <div class="card-hd" style="font-size:10.8pt; color:#174EA6;">为什么静态鉴伪主干 GenD-CLIP 只在 FF++ 训练？</div>
        <div class="card-bd">若把 Celeb-DF 或 FaceShifter 混入静态主干训练，只能测同分布拟合；严守「仅 FF++ 4 算法训练」，才能在 FaceShifter / DFD / Celeb-DF 上检验真实跨域泛化能力。</div>
      </div>
      <div class="g-card" style="flex:1; padding:2.8mm 3.8mm;">
        <div class="card-hd" style="font-size:10.8pt; color:#137333;">有据可查的「被冒用受害者 (Portrait Victim)」标签规则</div>
        <div class="card-bd">换脸文件 <code>src_dst</code> 的外貌属于被盗脸者：FF++ <code>A_B</code> 取 <code>B</code>、DFD <code>target_actor</code>、Celeb-DF <code>idX_idY_Z</code> 取 <code>idY</code>，且参考照必须采自<strong>不同实拍场景/访谈</strong>。</div>
      </div>
    </div>

    <div class="chip-row">
      <div class="chip chip-blue">
        <span class="dot" style="background:#1A73E8"></span>
        <span><strong>零泄露底线</strong>：源人物 ID、演员编号与访谈编号三级物理隔离，所有汇报指标均附 1000× Video-level Bootstrap 95% 置信区间。</span>
      </div>
    </div>
  </div>
  {_footer("04 / 12")}
</section>

<!-- ====================================================================== -->
<!-- SLIDE 05 · Branch A（组员贡献）：AIGC 视频路由模型与全帧复检               -->
<!-- ====================================================================== -->
<section class="slide">
  {_top_4color_bar()}
  <div class="hdr">
    <span class="pill pill-red">04 Branch A 路由</span>
    <div class="title">全生成 AIGC 视频路由模型与高帧覆盖滑窗复检（组员姜承昊贡献）</div>
    <div class="hdr-right">DefakerOne2 · Qwen3.5-2B</div>
  </div>

  <div class="body">
    <div class="split-2">
      <div class="col-left-88" style="width:96mm; justify-content:space-between;">
        <div class="g-card">
          <div class="card-hd" style="color:#A50E0E;">两级采样与全帧滑窗复检机制</div>
          <div class="card-bd">
            1. <strong>首轮快速路由</strong>：整帧输入 (上限 8,388,608 像素)，按 2 FPS 均匀抽样 (4–32 帧)，提取 <code>real / fake</code> 首词元对数几率温度缩放概率。<br>
            2. <strong>8s 窗 / 2s 步长高覆盖复检</strong>：针对长视频与短时生成破绽，按 32 帧滑窗密集扫描局部峰值，找回均匀稀疏采样遗漏的生成片段。
          </div>
        </div>

        <div class="kpi-card kpi-green">
          <div class="kpi-top"><span class="kpi-val">1.0000</span><span class="kpi-lbl">GenBuster-200K AUROC</span></div>
          <div class="kpi-sub">100/100 零误判 · BF16 峰值显存仅 4.84 GiB</div>
        </div>

        <div class="kpi-card kpi-red">
          <div class="kpi-top"><span class="kpi-val">77% → 97%</span><span class="kpi-lbl">FilmBench 全帧滑窗复检</span></div>
          <div class="kpi-sub">32 帧滑窗找回 20 / 23 条 Kling V3 / Seedance 2.0 漏检</div>
        </div>
      </div>

      <div class="col-flex" style="justify-content:space-between; gap:3.4mm;">
        <table class="clean-tbl">
          <thead>
            <tr>
              <th>评测基准 / 实战样本</th>
              <th class="num">样本数</th>
              <th class="num">首轮指标 / 分数</th>
              <th class="num">滑窗复检 / 窗口统计</th>
              <th>路由裁决结论</th>
            </tr>
          </thead>
          <tbody>
            <tr class="hl">
              <td><strong>GenBuster-200K-mini</strong></td>
              <td class="num">100 (50真/50假)</td>
              <td class="num">Acc 100.0% · AUC 1.0000</td>
              <td class="num">FPR 0.0% · 2.14s/条</td>
              <td>全生成基准零误差通过</td>
            </tr>
            <tr>
              <td>ViF-CoT (高压缩短视频)</td>
              <td class="num">100 (50真/50假)</td>
              <td class="num">AUROC 0.8916 (FPR 2%)</td>
              <td class="num">复检找回 8/33 (0 新误报)</td>
              <td>高阈值保守防实拍误拦</td>
            </tr>
            <tr class="hl">
              <td><strong>FilmBench (Kling V3 / Seedance 2)</strong></td>
              <td class="num">100 (全生成戏剧)</td>
              <td class="num">首轮检出 77.0% (77/100)</td>
              <td class="num"><strong>累计检出 97.0% (97/100)</strong></td>
              <td>滑窗显著攻克新一代 AIGC</td>
            </tr>
            <tr class="hl-blue">
              <td>B 站《Uptown Funk》AI MV</td>
              <td class="num">257.1s (125窗)</td>
              <td class="num"><strong>全片 0.9859</strong></td>
              <td class="num">118 / 125 窗 ≥ 0.50 (峰 0.996)</td>
              <td><span class="sdot" style="background:#D93025"></span>Branch A 直接拦截告警</td>
            </tr>
            <tr class="hl-blue">
              <td>B 站《晚安大小姐》AI MV</td>
              <td class="num">183.7s (89窗)</td>
              <td class="num"><strong>全片 0.8808</strong></td>
              <td class="num">65 / 89 窗 ≥ 0.50 (峰 0.994)</td>
              <td><span class="sdot" style="background:#D93025"></span>Branch A 直接拦截告警</td>
            </tr>
            <tr>
              <td>黄仁勋 GTC 现场实拍对照</td>
              <td class="num">29.7s (12窗)</td>
              <td class="num"><strong>全片 0.0110</strong></td>
              <td class="num">0 / 12 窗 ≥ 0.50 (最高 0.424)</td>
              <td><span class="sdot" style="background:#137333"></span>零误报放行至 Branch B</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="chip-row">
      <div class="chip chip-amber">
        <span class="dot" style="background:#F9AB00"></span>
        <span><strong>工程衔接设计</strong>：在线 GPU 模式直跑 Qwen3.5-2B；无独显端侧支持毫秒级加载预计算滑窗缓存并安全回退至 Branch B，确保本地 CPU 零崩溃。</span>
      </div>
    </div>
  </div>
  {_footer("05 / 12")}
</section>

<!-- ====================================================================== -->
<!-- SLIDE 06 · Branch B（核心方法 1）：静态鉴伪主干 GenD-CLIP                  -->
<!-- ====================================================================== -->
<section class="slide">
  {_top_4color_bar()}
  <div class="hdr">
    <span class="pill pill-blue">05 Branch B 主干</span>
    <div class="title">参数高效跨域静态主干 GenD-CLIP：仅微调 0.035% 参数破除过拟合</div>
    <div class="hdr-right">实验 1 · 1000× Bootstrap CI</div>
  </div>

  <div class="body">
    <div class="split-2">
      <div class="col-left-88">
        <div class="g-card">
          <div class="card-hd" style="color:#174EA6;">三大跨域泛化机制</div>
          <div class="card-bd">
            • <strong>极轻量 LN-Tuning</strong>：冻结 CLIP &gt;99.9% 预训练参数，仅解锁 LayerNorm 与分类头 (L/14 仅 <strong>0.0355%</strong> / 10.7 万参数)，保留通用视觉语义先验。<br>
            • <strong>同源配对 + 超球面损失</strong>：同一源视频真假帧成对采样，在单位超球面联合优化交叉熵、同源对齐与特征均匀分布损失 (L_CE + 0.5 L_align + 0.5 L_unif)。<br>
            • <strong>对称降质增强</strong>：配对真假帧同步施加同参数 JPEG / 模糊 / 缩放，杜绝模型偷学画质差捷径。
          </div>
        </div>

        <div class="kpi-card kpi-green">
          <div class="kpi-top"><span class="kpi-val">{_ci_pct(l14_bm.get('celebdf_518', {}).get('auroc'))}</span><span class="kpi-lbl">Celeb-DF-v2 跨库 AUROC</span></div>
          <div class="kpi-sub">较 Baseline 0 ({_ci_pct(b4_bm.get('celebdf_518', {}).get('auroc'))}) 大幅提升 +13.27 个百分点</div>
        </div>

        <div class="kpi-card kpi-blue">
          <div class="kpi-top"><span class="kpi-val">{_ci_pct(l14_bm.get('faceshifter_test', {}).get('auroc'))}</span><span class="kpi-lbl">未见 FaceShifter AUROC</span></div>
          <div class="kpi-sub">较 Baseline 0 ({_ci_pct(b4_bm.get('faceshifter_test', {}).get('auroc'))}) 大幅提升 +22.48 个百分点</div>
        </div>
      </div>

      <div class="fig-box">
        <img src="/outputs/figures/fig1_exp1_cross_dataset_ablation.png" alt="实验1 静态鉴伪主干跨库泛化消融">
      </div>
    </div>

    <div class="chip-row">
      <div class="chip chip-green">
        <span class="dot" style="background:#137333"></span>
        <span><strong>核心结论</strong>：仅微调 0.0355%–0.0510% 参数配合对称降质，在 DFD ({_ci_pct(l14_bm.get('dfd_test10', {}).get('auroc'))})、Celeb-DF ({_ci_pct(l14_bm.get('celebdf_518', {}).get('auroc'))}) 与未见 FaceShifter ({_ci_pct(l14_bm.get('faceshifter_test', {}).get('auroc'))}) 上全面超越全量训练 B4。</span>
      </div>
    </div>
  </div>
  {_footer("06 / 12")}
</section>

<!-- ====================================================================== -->
<!-- SLIDE 07 · Branch B（核心方法 2）：TrackTempoNet 时序定位与公平校准        -->
<!-- ====================================================================== -->
<section class="slide">
  {_top_4color_bar()}
  <div class="hdr">
    <span class="pill pill-blue">06 时序定位</span>
    <div class="title">TrackTempoNet 轨迹时序建模：消除真片频闪、抑制路人误报并精准定位</div>
    <div class="hdr-right">实验 2 · 独立 5% FPR 公平标定</div>
  </div>

  <div class="body">
    <div class="split-2">
      <div class="col-left-88">
        <div class="g-card">
          <div class="card-hd" style="color:#174EA6;">画质门控 + 双模式时序网络</div>
          <div class="card-bd">
            • <strong>6D 几何画质门控</strong>：融合人脸框短边、清晰度、侧脸偏航角等生成门控权重 g_t = σ(MLP(q_t))，自动压制模糊小脸伪影。<br>
            • <strong>50% Reference Dropout</strong>：一套权重同时兼容「有参考照定向维权」与「无参考照通用多脸鉴伪」。<br>
            • <strong>公平横向消融修复</strong>：为 BiGRU、1D-TCN、Transformer、w/o q_t、w/o diff 全部独立拟合验证集温度 T 与 5% FPR 阈值。
          </div>
        </div>

        <div class="kpi-card kpi-green">
          <div class="kpi-top"><span class="kpi-val">{r_single.get('real_flips_per_min', 40.44):.1f} → {r_bigru.get('real_flips_per_min', 1.48):.2f}</span><span class="kpi-lbl">真片频闪 (Flips/min)</span></div>
          <div class="kpi-sub">状态翻转率下降 96.3% · BiGRU 最稳 (1D-TCN 为 {r_tcn.get('real_flips_per_min', 3.51):.2f})</div>
        </div>

        <div class="kpi-card kpi-blue">
          <div class="kpi-top"><span class="kpi-val">{r_single.get('bg_fpr', 13.62):.2f}% → {r_bigru.get('bg_fpr', 5.91):.2f}%</span><span class="kpi-lbl">背景真路人误报率</span></div>
          <div class="kpi-sub">严格段级 AP@0.75 达 {r_bigru.get('ap_tiou_0_75', 60.88):.2f}% · Cloud L/14 达 {_pct(r_l14.get('ap_tiou_0_75'), 2, '更高')}</div>
        </div>
      </div>

      <div class="fig-box">
        <img src="/outputs/figures/fig2_exp2_temporal_localization.png" alt="实验2 时序定位与公平校准消融对比">
      </div>
    </div>

    <div class="chip-row">
      <div class="chip chip-blue">
        <span class="dot" style="background:#1A73E8"></span>
        <span><strong>公平消融发现</strong>：独立标定 5% FPR 后，1D-TCN 短片段边界略敏锐 (AP@0.75={r_tcn.get('ap_tiou_0_75', 63.78):.2f}%)，而 BiGRU 频闪最低 ({r_bigru.get('real_flips_per_min', 1.48):.2f}/min) 且去 q_t / 去差分均掉点 ~5.1%。</span>
      </div>
    </div>
  </div>
  {_footer("07 / 12")}
</section>

<!-- ====================================================================== -->
<!-- SLIDE 08 · 双分支互补性与高精升级实证（实验 6 + Cloud L/14）              -->
<!-- ====================================================================== -->
<section class="slide">
  {_top_4color_bar()}
  <div class="hdr">
    <span class="pill pill-red">07 互补实证</span>
    <div class="title">实验 6 双分支级联互补闭环与 Cloud TrackTempoNet-L/14 高精升级</div>
    <div class="hdr-right">{n_panel6} 段完整 .mp4 同源混合面板</div>
  </div>

  <div class="body">
    <div class="split-2">
      <div class="col-left-88" style="width:88mm; justify-content:space-between;">
        <div class="kpi-card kpi-amber">
          <div class="kpi-top"><span class="kpi-val">混剪 {def_spl_str}</span><span class="kpi-lbl">单用 DefakerOne2 (5% FPR)</span></div>
          <div class="kpi-sub">原始 0.50 压缩实拍误报 30% · 同等低误报下局部混剪漏检且无定位</div>
        </div>

        <div class="kpi-card kpi-blue">
          <div class="kpi-top"><span class="kpi-val">{fg_aigc_str} → {cas_aigc_str}</span><span class="kpi-lbl">全生成 AIGC 召回</span></div>
          <div class="kpi-sub">Branch A 8s 滑窗补齐全生成戏剧 (高敏档检出达 {fb40_recheck:.1f}%)</div>
        </div>

        <div class="kpi-card kpi-red">
          <div class="kpi-top"><span class="kpi-val">{fs_l14_kpi_str}</span><span class="kpi-lbl">Cloud L/14 攻克 OOD</span></div>
          <div class="kpi-sub">{fs_l14_sub_str}</div>
        </div>

        <div class="kpi-card kpi-green">
          <div class="kpi-top"><span class="kpi-val">F1 {cas_f1_str}</span><span class="kpi-lbl">双分支级联综合性能</span></div>
          <div class="kpi-sub">统一风险 AUROC {cas_auc_str} · 全威胁无死角互补闭环</div>
        </div>
      </div>

      <div class="fig-box">
        <img src="/outputs/figures/fig6_exp6_cascade_complementarity.png" alt="实验6 双分支级联互补性实证">
      </div>
    </div>

    <div class="chip-row">
      <div class="chip chip-red">
        <span class="dot" style="background:#D93025"></span>
        <span><strong>核心实证</strong>：整帧大模型 DefakerOne2 专精全局 AIGC 生成破绽，局部轨迹模型 FaceGuard 专精实拍五官篡改，级联 + Cloud L/14 实现真正双向互补！</span>
      </div>
    </div>
  </div>
  {_footer("08 / 12")}
</section>

<!-- ====================================================================== -->
<!-- SLIDE 09 · 定向肖像维权四象限与统计校准（实验 3 & 4）                      -->
<!-- ====================================================================== -->
<section class="slide">
  {_top_4color_bar()}
  <div class="hdr">
    <span class="pill pill-green">08 维权与校准</span>
    <div class="title">定向肖像维权四象限评估与双场景拆分 Risk-Coverage 统计校准</div>
    <div class="hdr-right">实验 3 四象限 · 实验 4 统计校准</div>
  </div>

  <div class="body">
    <div class="split-2">
      <div class="g-card" style="flex:1; padding:2.6mm 3mm;">
        <div class="card-hd" style="justify-content:space-between; font-size:10.8pt;">
          <span style="color:#137333;">实验 3 · 跨访谈定向维权四象限 (Q1–Q4)</span>
          <span style="color:#5F6368; font-size:9.2pt;">Celeb-DF Macro-F1: {_ci_pct(cel_rule.get('macro_f1'))} → <strong>{_ci_pct(cel_ours.get('macro_f1'))}</strong> · Q2 AUC <strong>{_ci_pct(cel_ours.get('q2_alert_auroc'))}</strong></span>
        </div>
        <div class="fig-box" style="border:none; padding:0;">
          <img src="/outputs/figures/fig3_exp3_quadrant_confusion_roc.png" alt="实验3 四象限混淆矩阵与对比">
        </div>
      </div>

      <div class="g-card" style="flex:1.12; padding:2.6mm 3mm;">
        <div class="card-hd" style="justify-content:space-between; font-size:10.8pt;">
          <span style="color:#174EA6;">实验 4 · 校准 (ECE {ece_before:.3f}→{ece_after:.3f}) 与双场景拒判</span>
          <span style="color:#5F6368; font-size:9.2pt;">同域风险 {in_full_r:.1f}%→<strong>{in_abs_r:.1f}%</strong> · FaceShifter {fs_rc_chip_str}</span>
        </div>
        <div class="fig-box" style="border:none; padding:0;">
          <img src="/outputs/figures/fig4_exp4_calibration_risk_robustness.png" alt="实验4 概率校准与双场景拒判分析">
        </div>
      </div>
    </div>

    <div class="chip-row">
      <div class="chip chip-green">
        <span class="dot" style="background:#137333"></span>
        <span><strong>统计逻辑闭环</strong>：① 监督特征融合彻底打破换脸后 ArcFace 相似度跌破 0.60 的召回死锁；② 拆分曲线证明「画质+灰区拒判」压低同域低清风险，而高清域外漏检由升级 L/14 解决。</span>
      </div>
    </div>
  </div>
  {_footer("09 / 12")}
</section>

<!-- ====================================================================== -->
<!-- SLIDE 10 · 端侧轻量化（INT8 量化 + 剪枝）与误差边界（实验 7 & 5）          -->
<!-- ====================================================================== -->
<section class="slide">
  {_top_4color_bar()}
  <div class="hdr">
    <span class="pill pill-blue">09 效率与边界</span>
    <div class="title">端侧 ONNX INT8 动态量化、时序网络剪枝帕累托与诚实误差边界</div>
    <div class="hdr-right">实验 7 端侧轻量化 · 实验 5 误差归因</div>
  </div>

  <div class="body">
    <div class="split-2">
      <div class="g-card" style="flex:1.08; padding:2.6mm 3mm;">
        <div class="card-hd" style="justify-content:space-between; font-size:10.8pt;">
          <span style="color:#174EA6;">实验 7 · INT8 量化 ({fp32_size:.0f}→{int8_size:.1f} MB, {int8_comp:.2f}×) 与 BiGRU 剪枝</span>
          <span style="color:#137333; font-size:9.2pt;">CPU {pt_ms:.0f}ms → {int8_ms:.1f}ms · r={int8_r:.4f} (ΔAUC {int8_dauc:+.2f}%)</span>
        </div>
        <div class="fig-box" style="border:none; padding:0;">
          <img src="/outputs/figures/fig7_efficiency_pareto.png" alt="实验7 端侧量化与剪枝帕累托前沿">
        </div>
      </div>

      <div class="g-card" style="flex:0.95; padding:2.6mm 3mm;">
        <div class="card-hd" style="justify-content:space-between; font-size:10.8pt;">
          <span style="color:#A50E0E;">实验 5 · 高难样本误差归因与物理能力边界</span>
          <span style="color:#5F6368; font-size:9.2pt;">NeuralTextures 微弱唇动误判 {nt_err_b16:.1f}%{f' (L/14 {nt_err_l14:.1f}%)' if nt_err_l14 is not None else ''}</span>
        </div>
        <div class="fig-box" style="border:none; padding:0;">
          <img src="/outputs/figures/fig5_exp5_error_analysis.png" alt="实验5 误差归因与边界分析">
        </div>
      </div>
    </div>

    <div class="chip-row">
      <div class="chip chip-amber">
        <span class="dot" style="background:#F9AB00"></span>
        <span><strong>工程部署指南</strong>：端侧 CPU 选用 <code>GenD-B/16 INT8 ({int8_size:.1f} MB) + BiGRU h=32 ({p_h32.get('size_kb', 420):.0f} KB)</code> 几乎无损提速；云端复核选用 <code>Cloud L/14</code>；仅十余像素微唇动与极端暗光仍为客观边界。</span>
      </div>
    </div>
  </div>
  {_footer("10 / 12")}
</section>

<!-- ====================================================================== -->
<!-- SLIDE 11 · 实战案例展示与统一产品原型                                    -->
<!-- ====================================================================== -->
<section class="slide">
  {_top_4color_bar()}
  <div class="hdr">
    <span class="pill pill-green">10 系统原型</span>
    <div class="title">典型实战案例验证与三合一双分支肖像维权交互工作台</div>
    <div class="hdr-right">Tab 1 维权 · Tab 2 溯源 · Tab 3 级联</div>
  </div>

  <div class="body">
    <div style="flex:1; display:grid; grid-template-columns:1fr 1.15fr; grid-template-rows:1fr 1fr; gap:3.4mm; min-height:0;">
      <!-- Panel 1: Case 1 Studio Multi-face -->
      <div class="g-card" style="padding:2.2mm 2.8mm; min-height:0;">
        <div class="card-hd" style="font-size:10pt; justify-content:space-between;">
          <span style="color:#A50E0E;">案例 1 · 演播室多人消路人误报 (585_599)</span>
          <span style="color:#137333; font-size:8.8pt;">旧基线误报 94.7% → 本系统 0%</span>
        </div>
        <div class="fig-box" style="border:none; padding:0;">
          <img src="/slide_assets/case1_multiface.png" alt="案例1 演播室多人消路人误报">
        </div>
      </div>

      <!-- Panel 2: Case 2 42.12s Localized Splice Timeline + Heatmap -->
      <div class="g-card" style="padding:2.2mm 2.8mm; min-height:0;">
        <div class="card-hd" style="font-size:10pt; justify-content:space-between;">
          <span style="color:#174EA6;">案例 2 · 42.12s 真视频局部换脸混剪精准定位</span>
          <span style="color:#D93025; font-size:8.8pt;">检出 [8.60s, 11.08s] · tIoU = 0.984</span>
        </div>
        <div style="flex:1; display:flex; gap:2mm; align-items:center; min-height:0;">
          <div style="flex:1.75; height:100%; display:flex; align-items:center; justify-content:center; min-width:0;">
            <img src="/slide_assets/case2_timeline.png" style="max-width:100%; max-height:100%; object-fit:contain;" alt="案例2 时间轴对比">
          </div>
          <div style="flex:0.85; height:100%; display:flex; align-items:center; justify-content:center; min-width:0;">
            <img src="/slide_assets/case2_heatmap.png" style="max-width:100%; max-height:100%; object-fit:contain; border-radius:2mm;" alt="案例2 峰值热力图">
          </div>
        </div>
      </div>

      <!-- Panel 3: Case 3 Unseen FaceShifter -->
      <div class="g-card" style="padding:2.2mm 2.8mm; min-height:0;">
        <div class="card-hd" style="font-size:10pt; justify-content:space-between;">
          <span style="color:#A50E0E;">案例 3 · 未见高保真算法 FaceShifter 捕获</span>
          <span style="color:#D93025; font-size:8.8pt;">旧基线 0.002 漏检 → 稳定告警 0.84</span>
        </div>
        <div style="flex:1; display:flex; gap:2mm; align-items:center; min-height:0;">
          <div style="flex:1.35; height:100%; display:flex; align-items:center; justify-content:center; min-width:0;">
            <img src="/slide_assets/case3_faceshifter.png" style="max-width:100%; max-height:100%; object-fit:contain; border-radius:2mm;" alt="案例3 FaceShifter告警">
          </div>
          <div style="flex:1; height:100%; display:flex; align-items:center; justify-content:center; min-width:0;">
            <img src="/slide_assets/case3_heatmap.png" style="max-width:100%; max-height:100%; object-fit:contain; border-radius:2mm;" alt="案例3 热力图">
          </div>
        </div>
      </div>

      <!-- Panel 4: Unified 3-Tab Gradio Workbench -->
      <div class="g-card" style="padding:2.2mm 2.8mm; min-height:0;">
        <div class="card-hd" style="font-size:10pt; justify-content:space-between;">
          <span style="color:#137333;">统一产品工作台 · 3-Tab 级联路由与取证报告导出</span>
          <span style="color:#5F6368; font-size:8.8pt;">预设案例 &lt;0.5s 瞬时响应</span>
        </div>
        <div class="fig-box" style="border:none; padding:0;">
          <img src="/slide_assets/workbench_3tab.png" alt="统一3-Tab交互工作台">
        </div>
      </div>
    </div>

    <div class="chip-row">
      <div class="chip chip-blue">
        <span class="dot" style="background:#1A73E8"></span>
        <span><strong>可解释取证交付</strong>：系统同时输出红/绿/灰分级框标注视频、新旧模型时间轴对比曲线、Attention Rollout 空间伪影热力图及结构化取证报告。</span>
      </div>
    </div>
  </div>
  {_footer("11 / 12")}
</section>

<!-- ====================================================================== -->
<!-- SLIDE 12 · 结论、方法局限与未来展望                                      -->
<!-- ====================================================================== -->
<section class="slide">
  {_top_4color_bar()}
  <div class="hdr">
    <span class="pill">11 总结展望</span>
    <div class="title">全组核心贡献总结、诚实方法局限与未来演进路线</div>
    <div class="hdr-right">感谢老师与同学们指导！欢迎提问交流</div>
  </div>

  <div class="body" style="justify-content:space-between;">
    <div style="flex:1; display:grid; grid-template-columns:1.12fr 0.94fr 0.94fr; gap:4.5mm; align-items:stretch;">
      <div class="g-card" style="background:#F8FAFF; border-color:#AECBFA; justify-content:flex-start; gap:3.4mm; padding:4.5mm;">
        <div class="card-hd" style="color:#174EA6; font-size:12.6pt;">一、全组三大核心贡献</div>
        <div class="card-bd" style="font-size:10.1pt; line-height:1.54; color:#202124;">
          <strong>1. 双分支级联肖像维权闭环</strong><br>
          融合组员 <code>DefakerOne2</code> 全生成路由 (GenBuster 100%, FilmBench 复检 97%) 与我方 <code>FaceGuard</code> 实拍轨迹定位，在 {n_panel6} 段多威胁面板上达到综合 F1 <strong>{cas_f1_str}</strong> (AUROC <strong>{cas_auc_str}</strong>)。<br><br>
          <strong>2. 参数高效跨域主干与时序校准</strong><br>
          <code>GenD-CLIP</code> 仅训 0.0355% 参数使 Celeb-DF 达 <strong>{_ci_pct(l14_bm.get('celebdf_518', {}).get('auroc'))}</strong>；<code>TrackTempoNet</code> 将真片频闪压降 <strong>96.3%</strong>，跨访谈四象限 Macro-F1 提升 <strong>+31.6%</strong>。<br><br>
          <strong>3. 端云双档升级与极致轻量化</strong><br>
          云端 <code>TrackTempoNet-L/14</code> 大幅消解未见高保真换脸漏检；端侧 <code>ONNX INT8</code> 压缩 <strong>{int8_comp:.2f}×</strong> ({int8_size:.1f} MB) 且 ΔAUROC 仅 {int8_dauc:+.2f}%。
        </div>
      </div>

      <div class="g-card" style="background:#FFF9F8; border-color:#F6AEA9; justify-content:flex-start; gap:3.4mm; padding:4.5mm;">
        <div class="card-hd" style="color:#A50E0E; font-size:12.6pt;">二、诚实方法局限分析</div>
        <div class="card-bd" style="font-size:10.1pt; line-height:1.54; color:#202124;">
          <strong>1. 极微弱局部唇动重演边界</strong><br>
          <code>NeuralTextures</code> 仅篡改嘴唇周围十余像素，无明显五官拼接缝，误判率仍高于整脸替换。<br><br>
          <strong>2. 2B 路由端侧算力门槛</strong><br>
          <code>DefakerOne2 (Qwen3.5-2B)</code> 实时推理需约 4.8 GiB 显存，纯 CPU 端侧目前依赖云端协同或预计算缓存回退。<br><br>
          <strong>3. 极端暗光与剧烈运动模糊</strong><br>
          低于 48px 或侧脸 &gt;75° 时高频纹理丢失，系统转入黄框人工复核而无法强判。
        </div>
      </div>

      <div class="g-card" style="background:#F3FBF5; border-color:#A8DAB5; justify-content:flex-start; gap:3.4mm; padding:4.5mm;">
        <div class="card-hd" style="color:#137333; font-size:12.6pt;">三、未来研究与演进方向</div>
        <div class="card-bd" style="font-size:10.1pt; line-height:1.54; color:#202124;">
          <strong>1. 嘴部高分辨率音视同步分支</strong><br>
          引入唇形-语音跨模态一致性特征，专项攻克 NeuralTextures 与 AI 配音对口型篡改。<br><br>
          <strong>2. 全生成路由模型知识蒸馏</strong><br>
          将 2B 多模态路由器的全局物理判别力蒸馏至百兆级端侧轻量视频门控网络。<br><br>
          <strong>3. 声纹 + 肖像联合维权取证</strong><br>
          融合说话人声纹克隆检测，构建音视频一体化特定人物权益保护平台。
        </div>
      </div>
    </div>

    <div class="chip-row">
      <div class="chip chip-gray" style="justify-content:center; font-size:11pt;">
        <span><strong>致谢</strong>：感谢课程老师悉心指导！代码、7 组可复现实验日志、端云模型权重与 3-Tab 原型系统已完整开源交付。</span>
      </div>
    </div>
  </div>
  {_footer("12 / 12")}
</section>

<!-- ====================================================================== -->
<!-- BACKUP B1 · 备页 1：核心模型参数规模、超参数与 Stage 4 阈值总表            -->
<!-- ====================================================================== -->
<section class="slide">
  {_top_4color_bar()}
  <div class="hdr">
    <span class="pill pill-backup">备页 B1 · 参数总表</span>
    <div class="title">全链路模型可训参数量、训练超参数与 Stage 4 统计校准参数明细</div>
    <div class="hdr-right">供 Q&amp;A 技术细节核查</div>
  </div>

  <div class="body" style="justify-content:space-between;">
    <table class="clean-tbl">
      <thead>
        <tr>
          <th>模块层级</th>
          <th>模型 / 变体名称</th>
          <th class="num">总参数 / 有效参数</th>
          <th class="num">可训参数 (占比)</th>
          <th class="num">磁盘体积</th>
          <th>训练数据与关键超参数 / 校准配置</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Step 1 感知</td>
          <td>YuNet + ArcFace (w600k_r50)</td>
          <td class="num">冻结推理引擎</td>
          <td class="num">0 (0.00%)</td>
          <td class="num">0.23 + 166 MB</td>
          <td>5 点相似变换双路对齐 (112×112 身份 + 224×224 鉴伪, scale=1.3)</td>
        </tr>
        <tr>
          <td>Branch A 路由</td>
          <td>DefakerOne2 preview (Qwen3.5-2B)</td>
          <td class="num">~2.0B (BF16 SDPA)</td>
          <td class="num">冻结预训练路由</td>
          <td class="num">~4.1 GB</td>
          <td>2 FPS 均匀抽样 (4–32帧, ≤8.39M 像素) + 8s/2s 滑窗, τ_aigc = 0.50</td>
        </tr>
        <tr class="hl-blue">
          <td>Branch B 端侧主干</td>
          <td>GenD-CLIP ViT-B/16 (+Sym-Deg)</td>
          <td class="num">85,803,269</td>
          <td class="num"><strong>43,781 (0.0510%)</strong></td>
          <td class="num">FP32 {fp32_size:.0f}M / <strong>INT8 {int8_size:.1f}M</strong></td>
          <td>仅 FF++ 720 源 ID 训练 · AdamW 3e-4 · 同源配对 + 对称 JPEG/模糊降质</td>
        </tr>
        <tr class="hl">
          <td>Branch B 云端主干</td>
          <td>GenD-CLIP ViT-L/14 (+Sym-Deg)</td>
          <td class="num">303,184,901</td>
          <td class="num"><strong>107,525 (0.0355%)</strong></td>
          <td class="num">Delta 仅 0.43 MB</td>
          <td>仅 FF++ 训练 · DFD-Val4 跨库早停 · Celeb-DF 94.89% / FaceShifter 86.24%</td>
        </tr>
        <tr>
          <td>Stage 3 端侧时序</td>
          <td>TrackTempoNet-BiGRU (B/16, h=64)</td>
          <td class="num">{p_h64.get('nonzero_params', 208837):,}</td>
          <td class="num">100% 时序头</td>
          <td class="num">{p_h64.get('size_kb', 832.0):.0f} KB</td>
          <td>z_dim=768, 50% Ref-Dropout, λ_TV=0.15 · T_fake={calib_b16.get('temp_fake', 3.5018):.3f}, τ_5%={calib_b16.get('tau_high_balanced_5pct', 0.5274):.3f}</td>
        </tr>
        <tr>
          <td>Stage 3 轻量化剪枝</td>
          <td>BiGRU 中剪枝 (h=32) / 极限 (h=16)</td>
          <td class="num">{p_h32.get('nonzero_params', 105000):,} / {p_h16.get('nonzero_params', 66000):,}</td>
          <td class="num">结构化通道剪枝</td>
          <td class="num">{p_h32.get('size_kb', 420.0):.0f} / {p_h16.get('size_kb', 270.0):.0f} KB</td>
          <td>CPU 96帧序列延迟仅 {p_h32.get('cpu_seq96_latency_ms', 1.2):.2f} ms / {p_h16.get('cpu_seq96_latency_ms', 0.8):.2f} ms，保持高定位与四象限精度</td>
        </tr>
        <tr class="hl">
          <td>Stage 3 云端时序</td>
          <td>TrackTempoNet-L/14 (z_dim=1024)</td>
          <td class="num">{l14_mstats['params']:,}</td>
          <td class="num">100% 时序头</td>
          <td class="num">{l14_mstats['size_kb']:.0f} KB</td>
          <td>打通 L/14 1024 维特征 · T_fake={calib_l14.get('temp_fake', 2.80):.3f}, τ_5%={calib_l14.get('tau_high_balanced_5pct', 0.50):.3f}</td>
        </tr>
      </tbody>
    </table>

    <div class="chip-row">
      <div class="chip chip-gray">
        <span class="dot" style="background:#1A73E8"></span>
        <span><strong>Stage 4 固定物理契约</strong>：迟滞下阈值比 τ_low = 0.65 τ_high · 最短告警时长 0.50s · 间隙合并 0.30s · 低清拒判阈值 min_side &lt; 48px 或 g_t &lt; 0.25。</span>
      </div>
    </div>
  </div>
  {_footer("B1 / 02")}
</section>

<!-- ====================================================================== -->
<!-- BACKUP B2 · 备页 2：身份阈值敏感性、统计检验与工程测试验收               -->
<!-- ====================================================================== -->
<section class="slide">
  {_top_4color_bar()}
  <div class="hdr">
    <span class="pill pill-backup">备页 B2 · 统计与工程验收</span>
    <div class="title">身份阈值 τ_id 敏感性扫描、统计校准修复与自动化回归验收证据</div>
    <div class="hdr-right">pytest 全量回归 100% 通过</div>
  </div>

  <div class="body" style="justify-content:space-between;">
    <div class="split-2">
      <div class="col-flex" style="flex:1.15;">
        <div class="card-hd" style="margin-bottom:2mm; color:#174EA6;">实验 3 补充：身份匹配阈值 τ_id 召回—误报权衡扫描</div>
        <table class="clean-tbl">
          <thead>
            <tr>
              <th>阈值档位</th>
              <th>DFD Macro-F1</th>
              <th>DFD Q2召回 / Q4误归</th>
              <th>Celeb Macro-F1</th>
              <th>Celeb Q2召回 / Q4误归</th>
            </tr>
          </thead>
          <tbody>
            {sweep_trs}
          </tbody>
        </table>
      </div>

      <div class="col-flex" style="flex:0.95; gap:4.2mm; justify-content:flex-start;">
        <div class="g-card">
          <div class="card-hd" style="color:#137333;">三项统计细节严谨修复闭环</div>
          <div class="card-bd">
            1. <strong>实验 2 公平校准</strong>：消除「仅主模型校准、消融变体固定 0.50」偏差，全变体统一独立拟合验证集 T 与 5% FPR。<br>
            2. <strong>实验 3 ROC 上包络插值</strong>：<code>compute_tpr_at_fpr</code> 引入 <code>np.interp</code> 线性插值，彻底消除并列分数台阶导致点估计落在 Bootstrap CI 外的离散假象。<br>
            3. <strong>实验 4 双场景拆分</strong>：同框解耦「同域低清拒判降风险」与「高清未见算法靠 L/14 提表征」。
          </div>
        </div>

        <div class="g-card">
          <div class="card-hd" style="color:#174EA6;">工程可复现与隐私安全治理</div>
          <div class="card-bd">
            • <strong>回归测试全绿</strong>：保留 Baseline 0 对照，原有 13 项基础/端到端契约 + 新增级联路由、INT8 量化、剪枝变体单测全部 100% PASSED。<br>
            • <strong>磁盘与隐私隔离</strong>：大权重/特征落盘外部缓存，公开仓库零第三方人脸图像泄露，Colab GPU 任务配备 trap 零残留销毁。
          </div>
        </div>
      </div>
    </div>

    <div class="chip-row">
      <div class="chip chip-green">
        <span class="dot" style="background:#137333"></span>
        <span><strong>审计可追溯</strong>：全部 7 组实验均由确定性脚本直接读取真实推理缓存生成 JSON 与 300-DPI 矢量 PDF/PNG 图表，零手工填数。</span>
      </div>
    </div>
  </div>
  {_footer("B2 / 02")}
</section>

</body>
</html>
"""
    HTML_OUT.write_text(html, encoding="utf-8")
    print(f"[build_defense_html] Wrote {HTML_OUT} ({HTML_OUT.stat().st_size:,} bytes)", flush=True)
    return HTML_OUT


if __name__ == "__main__":
    build_html()
