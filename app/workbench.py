"""FaceGuard Unified Three-Tab Gradio Workbench.

- Tab 1: Targeted Portrait Verification & Video Forgery Inspection (5-state matrix + temporal localization)
- Tab 2: Built-in Gallery 1:N Face-Swap Attribution
- Tab 3: Dual-Branch Cascade Portrait Rights Screening (Branch A `DefakerOne2` AIGC Router + Branch B `FaceGuard` Real-Shoot Face-Swap Localization)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Optional

from src.env_config import PROJECT_ROOT, configure_environment

configure_environment()
for _npk in ("NO_PROXY", "no_proxy"):
    _cur = os.environ.get(_npk, "")
    if "127.0.0.1" not in _cur:
        os.environ[_npk] = f"{_cur},127.0.0.1,localhost".lstrip(",")

import gradio as gr

from src.cascade.unified_pipeline import UnifiedPortraitScreeningPipeline
from src.config import GALLERY_DIR, PRESETS_DIR
from src.pipeline import FaceGuardEngine

_ENGINE: Optional[FaceGuardEngine] = None
_UNIFIED_PIPELINE: Optional[UnifiedPortraitScreeningPipeline] = None


def get_engine() -> FaceGuardEngine:
    """Lazy singleton loader for FaceGuardEngine."""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = FaceGuardEngine()
    return _ENGINE


def get_unified_pipeline() -> UnifiedPortraitScreeningPipeline:
    """Lazy singleton loader for UnifiedPortraitScreeningPipeline."""
    global _UNIFIED_PIPELINE
    if _UNIFIED_PIPELINE is None:
        _UNIFIED_PIPELINE = UnifiedPortraitScreeningPipeline(faceguard_engine=get_engine())
    return _UNIFIED_PIPELINE


def _format_verdict_card(report_dict: dict[str, Any]) -> str:
    level = report_dict.get("verdict_level", "abstain")
    color_map = {
        "alert": ("#FEF2F2", "#DC2626", "#991B1B"),
        "warn": ("#FFFBEB", "#D97706", "#92400E"),
        "safe": ("#ECFDF5", "#059669", "#065F46"),
        "abstain": ("#F8FAFC", "#64748B", "#334155"),
    }
    bg, border, fg = color_map.get(level, color_map["abstain"])
    mode_zh = "定向肖像维权模式（含参考照）" if report_dict.get("has_ref") else "全员通用多脸鉴伪模式（无参考照）"
    thr_zh = "严格 1% FPR" if report_dict.get("operating_mode") == "strict_1pct" else "均衡 5% FPR"

    rows = []
    for t in report_dict.get("tracklets", []):
        ivs = ", ".join(f"{iv['t_start']:.1f}s–{iv['t_end']:.1f}s" for iv in t["intervals"]) or "—"
        id_s = f"{t['id_match_prob']:.3f} (cos={t['id_cosine_mean']:.2f})" if report_dict.get("has_ref") else "—"
        rows.append(
            f"<tr><td>#{t['track_id']}</td><td>{t['state_label']}</td>"
            f"<td><b>{t['track_fake_prob']:.3f}</b></td><td>{id_s}</td>"
            f"<td>{t['forgery_subtype']}</td><td>{ivs}</td></tr>"
        )
    table_html = (
        "<table style='width:100%;border-collapse:collapse;font-size:13px;margin-top:8px;'>"
        "<thead><tr style='background:#F1F5F9;text-align:left;'>"
        "<th style='padding:6px;'>轨迹</th><th style='padding:6px;'>业务状态</th>"
        "<th style='padding:6px;'>伪造概率</th><th style='padding:6px;'>身份匹配</th>"
        "<th style='padding:6px;'>篡改倾向</th><th style='padding:6px;'>可疑时段</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
    return f"""
    <div style="background:{bg};border-left:5px solid {border};border-radius:8px;padding:14px 16px;color:{fg};">
      <div style="font-size:12px;opacity:0.85;margin-bottom:4px;">模式：{mode_zh} ｜ 档位：{thr_zh} ｜ 视频：{report_dict.get('video_name')}</div>
      <div style="font-size:17px;font-weight:700;line-height:1.4;">{report_dict.get('headline_verdict')}</div>
    </div>
    {table_html}
    """


def _resolve_preset_file(
    case_dir: Path,
    raw_path: Optional[str],
    fallback_name: Optional[str] = None,
) -> Optional[str]:
    """Resolve preset output paths across machines (supports relative & relocated paths)."""
    if raw_path:
        p = Path(raw_path)
        if p.is_file():
            return str(p)
        rel_p = PROJECT_ROOT / raw_path.replace("\\", "/")
        if rel_p.is_file():
            return str(rel_p)
        by_name = case_dir / Path(raw_path.replace("\\", "/")).name
        if by_name.is_file():
            return str(by_name)
    if fallback_name:
        fb = case_dir / fallback_name
        if fb.is_file():
            return str(fb)
    return None


def load_preset_case(case_key: str, mode_choice: str):
    """Instant (<0.5s) load of pre-rendered defense preset outputs."""
    mode = "strict_1pct" if "1%" in mode_choice else "balanced_5pct"
    case_dir = PRESETS_DIR / case_key
    report_json = case_dir / f"report_{mode}.json"
    if not report_json.is_file():
        report_json = case_dir / "report_balanced_5pct.json"
    if not report_json.is_file():
        return None, f"<p>预设案例 {case_key} 尚未预渲染。</p>", None, None, None, None

    data = json.loads(report_json.read_text(encoding="utf-8"))
    verdict_html = _format_verdict_card(data)
    return (
        _resolve_preset_file(case_dir, data.get("annotated_video_path"), f"annotated_{mode}.mp4"),
        verdict_html,
        _resolve_preset_file(case_dir, data.get("timeline_plot_path"), f"timeline_{mode}.png"),
        _resolve_preset_file(case_dir, data.get("heatmap_image_path"), "peak_heatmap_pair.png"),
        _resolve_preset_file(case_dir, data.get("report_md_path"), f"report_{mode}.md"),
        _resolve_preset_file(case_dir, data.get("report_html_path"), f"report_{mode}.html"),
    )


def _extract_uploaded_refs(ref_files: Any) -> list[str]:
    refs: list[str] = []
    if ref_files:
        for rf in ref_files[:3]:
            if isinstance(rf, str):
                refs.append(rf)
            elif hasattr(rf, "name"):
                refs.append(rf.name)
            elif isinstance(rf, tuple) and len(rf) >= 1:
                refs.append(rf[0])
    return refs


def run_live_verification(video_file, ref_files, mode_choice: str):
    if not video_file:
        return None, "<p style='color:#DC2626'>请先上传待核查视频，或点击左侧预设答辩案例按钮。</p>", None, None, None, None
    mode = "strict_1pct" if "1%" in mode_choice else "balanced_5pct"
    refs = _extract_uploaded_refs(ref_files)

    engine = get_engine()
    report = engine.verify_video(
        video_path=video_file,
        ref_images=refs if refs else None,
        operating_mode=mode,
        render_outputs=True,
    )
    d = report.to_dict()
    return (
        d["annotated_video_path"],
        _format_verdict_card(d),
        d["timeline_plot_path"],
        d["heatmap_image_path"],
        d["report_md_path"],
        d["report_html_path"],
    )


def list_gallery_summary(force_refresh: bool = False) -> str:
    engine = get_engine()
    g = engine.load_gallery(force_refresh=force_refresh)
    if not g:
        return "当前 `gallery/` 名单库为空，请放入 `gallery/<人物名>/照片.jpg`。"
    names = sorted(g.keys())
    preview = "、".join(names[:12]) + (f" …等共 {len(names)} 位人物" if len(names) > 12 else f"（共 {len(names)} 位人物）")
    return f"已加载内置人物库：**{preview}**（支持随时向 `gallery/<姓名>/` 放入新照片后点击刷新热加载）"


def run_gallery_attribution(video_file, mode_choice: str):
    if not video_file:
        return None, "<p style='color:#DC2626'>请先上传疑似换脸视频。</p>", []
    mode = "strict_1pct" if "1%" in mode_choice else "balanced_5pct"
    engine = get_engine()
    res = engine.attribute_from_gallery(video_file, operating_mode=mode, top_k=3)

    cards_html = []
    gallery_thumbs = []
    for trk in res["track_attributions"]:
        ivs = ", ".join(f"{iv['t_start']:.1f}s–{iv['t_end']:.1f}s" for iv in trk["intervals"]) or "全段/未跨越片段阈值"
        rows = ""
        for rank, m in enumerate(trk["top_matches"], start=1):
            rows += (
                f"<tr><td>Top-{rank}</td><td><b>{m['person_name']}</b></td>"
                f"<td>{m['cosine_max']:.4f} (均值 {m['cosine_mean']:.4f})</td>"
                f"<td>{m['id_match_prob']:.4f}</td><td>{ivs}</td></tr>"
            )
            if m.get("thumb_path"):
                gallery_thumbs.append((m["thumb_path"], f"Top-{rank}: {m['person_name']} (cos={m['cosine_max']:.3f})"))
        cards_html.append(
            f"<div style='border:1px solid #E2E8F0;border-radius:8px;padding:12px;margin-bottom:10px;'>"
            f"<div><b>疑似伪造轨迹 #{trk['track_id']}</b> ｜ 伪造概率：<b>{trk['track_fake_prob']:.3f}</b> ｜ 时段：{ivs}</div>"
            f"<table style='width:100%;border-collapse:collapse;font-size:13px;margin-top:6px;'>"
            f"<thead><tr style='background:#F1F5F9;text-align:left;'>"
            f"<th>排名</th><th>疑似被冒用人物</th><th>ArcFace 相似度</th><th>融合匹配概率</th><th>出现时段</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>"
        )
    if not cards_html:
        cards_html.append("<p>未检测到人脸轨迹。</p>")
    return res["annotated_video_path"], "\n".join(cards_html), gallery_thumbs


def run_preset_attribution(case_key: str, mode_choice: str):
    case_dir = PRESETS_DIR / case_key
    src = case_dir / "source.mp4"
    if not src.is_file() and case_key == "case_1":
        src = Path("data/FaceForensics++-sample/manipulated_sequences/Deepfakes/c23/videos/585_599.mp4")
    if not src.is_file():
        return None, "<p>示例视频未找到。</p>", []
    return run_gallery_attribution(str(src), mode_choice)


def _format_cascade_routing_card(data: dict[str, Any]) -> str:
    """Render visual dual-branch routing diagram + detailed decision evidence card for Tab 3."""
    cat = data.get("category", "NORMAL_TARGET_REAL")
    is_aigc_hit = cat == "AIGC_SYNTHETIC_ALERT"
    is_swap_hit = cat == "REAL_SHOOT_FACE_SWAP_ALERT"
    is_filtered = cat == "FILTERED_NO_TARGET_FACE"

    step1_bg = "#F1F3F4" if is_filtered else "#E8F0FE"
    step1_bd = "#9AA0A6" if is_filtered else "#1A73E8"

    ba_bg = "#FCE8E6" if is_aigc_hit else ("#F1F3F4" if is_filtered else "#E6F4EA")
    ba_bd = "#D93025" if is_aigc_hit else ("#DADCE0" if is_filtered else "#137333")
    d_score = data.get("defaker_score")
    ba_score_txt = f"score = {d_score:.4f}" if d_score is not None else "CPU 安全转入 Branch B"

    bb_active = not is_aigc_hit and not is_filtered
    bb_bg = "#FCE8E6" if is_swap_hit else ("#E6F4EA" if bb_active else "#F8F9FA")
    bb_bd = "#D93025" if is_swap_hit else ("#137333" if bb_active else "#DADCE0")
    bb_status_txt = (
        "已跳过 (Branch A 直接拦截)"
        if is_aigc_hit
        else ("未进入 (Step 1 已过滤)" if is_filtered else ("🔴 检出换脸与时段" if is_swap_hit else "🟢 实拍真实放行"))
    )

    out_bg = "#FCE8E6" if data.get("is_abnormal_infringement") else "#E6F4EA"
    out_bd = "#D93025" if data.get("is_abnormal_infringement") else "#137333"
    out_fg = "#A50E0E" if data.get("is_abnormal_infringement") else "#137333"

    steps_li = "".join(f"<li style='margin:4px 0;'>{s}</li>" for s in data.get("routing_path", []))

    wins_html = ""
    windows = data.get("windows") or []
    if windows:
        w_rows = "".join(
            f"<tr><td style='padding:4px 8px;'>{w['window_start_s']:.1f}s – {w['window_end_s']:.1f}s</td>"
            f"<td style='padding:4px 8px;'><b>{w['score_fake']:.4f}</b></td>"
            f"<td style='padding:4px 8px;color:{'#D93025' if w['score_fake'] >= 0.5 else '#137333'};'>"
            f"{'疑似 AI 生成 (≥0.5)' if w['score_fake'] >= 0.5 else '倾向实拍 (<0.5)'}</td></tr>"
            for w in windows[:8]
        )
        wins_html = (
            "<div style='margin-top:10px;'><b>Branch A · DefakerOne2 (8s 窗口 / 2s 步长) 滑窗检测抽样：</b>"
            "<table style='width:100%;border-collapse:collapse;font-size:12.5px;margin-top:4px;border:1px solid #E2E8F0;'>"
            "<thead><tr style='background:#F8FAFC;text-align:left;'><th style='padding:4px 8px;'>时间窗口</th>"
            "<th style='padding:4px 8px;'>DefakerOne2 伪造分</th><th style='padding:4px 8px;'>窗口状态</th></tr></thead>"
            f"<tbody>{w_rows}</tbody></table></div>"
        )

    bb_html = ""
    if isinstance(data.get("branch_b_detail"), dict) and "tracklets" in data["branch_b_detail"]:
        bb_html = "<div style='margin-top:10px;'><b>Branch B · FaceGuard 逐轨迹鉴伪与时段定位明细：</b>" + _format_verdict_card(
            data["branch_b_detail"]
        ) + "</div>"

    return f"""
    <div style="border:1.5px solid {out_bd};background:{out_bg};border-radius:10px;padding:14px 16px;margin-bottom:12px;">
      <div style="font-size:12px;color:#5F6368;">样例：{data.get('title', data.get('video_name'))} ｜ 触发路径：{data.get('triggered_branch')}</div>
      <div style="font-size:18px;font-weight:700;color:{out_fg};margin-top:4px;">{data.get('category_label')}</div>
    </div>

    <div style="display:flex;gap:10px;align-items:stretch;margin-bottom:12px;font-size:12.5px;">
      <div style="flex:1;background:{step1_bg};border:1.5px solid {step1_bd};border-radius:8px;padding:10px;">
        <div style="font-weight:700;color:#174EA6;">Step 1 · 目标人脸召回</div>
        <div style="margin-top:4px;color:#3C4043;">YuNet + ArcFace 快速扫帧<br>{data.get('target_recall_detail', '')}</div>
      </div>
      <div style="display:flex;align-items:center;font-weight:700;color:#5F6368;">→</div>
      <div style="flex:1.15;background:{ba_bg};border:1.5px solid {ba_bd};border-radius:8px;padding:10px;">
        <div style="font-weight:700;color:#202124;">Step 2 · Branch A (DefakerOne2)</div>
        <div style="margin-top:4px;color:#3C4043;">Qwen3.5-2B 全画面 AI 检测<br><b>{ba_score_txt}</b></div>
      </div>
      <div style="display:flex;align-items:center;font-weight:700;color:#5F6368;">→</div>
      <div style="flex:1.25;background:{bb_bg};border:1.5px solid {bb_bd};border-radius:8px;padding:10px;">
        <div style="font-weight:700;color:#202124;">Step 3 · Branch B (FaceGuard)</div>
        <div style="margin-top:4px;color:#3C4043;">GenD-CLIP + TrackTempoNet<br><b>{bb_status_txt}</b></div>
      </div>
    </div>

    <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:10px 14px;font-size:13px;">
      <b>级联判定流程：</b>
      <ul style="margin:6px 0 0 18px;padding:0;">{steps_li}</ul>
    </div>
    {wins_html}
    {bb_html}
    """


def load_cascade_showcase(showcase_key: str, mode_choice: str):
    """Instant load of unified dual-branch showcase cases (teammate AIGC + our FaceGuard cases)."""
    mode = "strict_1pct" if "1%" in mode_choice else "balanced_5pct"
    data = UnifiedPortraitScreeningPipeline.load_showcase_preset(showcase_key, operating_mode=mode)
    card_html = _format_cascade_routing_card(data)

    vid_p = None
    tl_p = None
    hm_p = None
    if showcase_key.startswith("case_"):
        case_dir = PRESETS_DIR / showcase_key
        vid_p = _resolve_preset_file(case_dir, data.get("annotated_video_path"), f"annotated_{mode}.mp4")
        tl_p = _resolve_preset_file(case_dir, data.get("timeline_plot_path"), f"timeline_{mode}.png")
        hm_p = _resolve_preset_file(case_dir, data.get("heatmap_image_path"), "peak_heatmap_pair.png")
    return card_html, vid_p, tl_p, hm_p


def run_live_cascade_screening(video_file, ref_files, mode_choice: str):
    """Run live unified dual-branch screening on user-uploaded video + reference photos."""
    if not video_file:
        return "<p style='color:#DC2626'>请先上传待筛查视频，或点击下方 5 个双分支级联实测案例按钮。</p>", None, None, None
    mode = "strict_1pct" if "1%" in mode_choice else "balanced_5pct"
    refs = _extract_uploaded_refs(ref_files)
    pipe = get_unified_pipeline()
    rec = pipe.screen_video(
        video_path=video_file,
        ref_images=refs if refs else None,
        operating_mode=mode,
        render_branch_b_outputs=True,
    )
    d = rec.to_dict()
    ba = d.get("branch_a_route") or {}
    bb = d.get("branch_b_report") or {}
    view_data = {
        "title": d["video_name"],
        "video_name": d["video_name"],
        "category": d["category"],
        "category_label": d["category_label"],
        "is_abnormal_infringement": d["is_abnormal_infringement"],
        "triggered_branch": d["triggered_branch"],
        "routing_path": d["routing_path"],
        "defaker_score": ba.get("whole_video_score"),
        "windows": ba.get("windows", []),
        "target_recall_detail": (
            f"匹配帧 {d['step1_recall']['matched_frames']}/{d['step1_recall']['sampled_frames']} "
            f"(max_cos={d['step1_recall']['max_cosine']:.3f})"
        ),
        "branch_b_detail": bb if bb else None,
    }
    return (
        _format_cascade_routing_card(view_data),
        bb.get("annotated_video_path"),
        bb.get("timeline_plot_path"),
        bb.get("heatmap_image_path"),
    )


def build_app(selected_tab: str = "tab1") -> gr.Blocks:
    with gr.Blocks(title="FaceGuard V2 · 面向肖像权保护的 AI 视频鉴别与换脸定位工作台") as demo:
        gr.Markdown(
            "# 面向肖像权保护的 AI 视频鉴别与换脸定位系统 (`DefakerOne2` + `FaceGuard`)\n"
            "**双分支级联架构**：`Step 1 目标人脸快速召回 (YuNet + ArcFace)` → "
            "`Branch A 全画面 AI 视频检测 (DefakerOne2 · Qwen3.5-2B)` → "
            "`Branch B 实拍局部换脸鉴伪与时段定位 (GenD-CLIP + TrackTempoNet)`。"
        )

        with gr.Tabs(selected=selected_tab):
            with gr.Tab("Tab 1 · 特定人物肖像维权与视频真伪核查", id="tab1"):
                with gr.Row():
                    with gr.Column(scale=4):
                        vid_in = gr.Video(label="① 上传待核查视频", sources=["upload"])
                        ref_in = gr.File(
                            label="②（可选）上传 1~3 张受保护人物真实参考照（不传则自动切换全员通用鉴伪模式）",
                            file_count="multiple",
                            file_types=["image"],
                        )
                        mode_in = gr.Radio(
                            choices=["均衡 5% FPR（推荐）", "严格 1% FPR（低误报）"],
                            value="均衡 5% FPR（推荐）",
                            label="③ 误报率控制档位（按验证集真实视频 5% / 1% 误报率标定阈值）",
                        )
                        run_btn = gr.Button("开始核查分析", variant="primary")

                        gr.Markdown("### ④ 一键秒开预设答辩案例（0.5s 预缓存加载）")
                        with gr.Row():
                            p1_btn = gr.Button("案例1：演播室多人消路人误报 (585_599)")
                            p2_btn = gr.Button("案例2：42秒真视频局部换脸混剪定位")
                        with gr.Row():
                            p3_btn = gr.Button("案例3：未见算法 FaceShifter 新旧对比")
                            p4_btn = gr.Button("案例4：Celeb-DF-v2 明星跨访谈维权")

                    with gr.Column(scale=6):
                        vid_out = gr.Video(label="① 分级框标注视频（🟢本人真实 / 🔴肖像侵权 / ⚪路人或低清静默）")
                        verdict_out = gr.HTML(label="② 鉴定结论与可疑时间段卡片")
                        timeline_out = gr.Image(label="③ 时间轴风险对比折线图（红实线：本系统 vs 灰虚线：旧基线 B4）", type="filepath")
                        with gr.Row():
                            heatmap_out = gr.Image(label="④ 关键证据帧空间异常热力图", type="filepath")
                            with gr.Column():
                                md_out = gr.File(label="导出 Markdown 核验报告")
                                html_out = gr.File(label="导出 HTML 核验报告")

                outputs_t1 = [vid_out, verdict_out, timeline_out, heatmap_out, md_out, html_out]
                run_btn.click(run_live_verification, inputs=[vid_in, ref_in, mode_in], outputs=outputs_t1)
                p1_btn.click(lambda m: load_preset_case("case_1", m), inputs=[mode_in], outputs=outputs_t1)
                p2_btn.click(lambda m: load_preset_case("case_2", m), inputs=[mode_in], outputs=outputs_t1)
                p3_btn.click(lambda m: load_preset_case("case_3", m), inputs=[mode_in], outputs=outputs_t1)
                p4_btn.click(lambda m: load_preset_case("case_4", m), inputs=[mode_in], outputs=outputs_t1)

            with gr.Tab("Tab 2 · 内置人物库 1:N 换脸溯源（到底盗用了谁的脸？）", id="tab2"):
                with gr.Row():
                    with gr.Column(scale=4):
                        t2_vid_in = gr.Video(label="上传疑似换脸视频（无需指定参考照）", sources=["upload"])
                        t2_mode = gr.Radio(
                            choices=["均衡 5% FPR（推荐）", "严格 1% FPR（低误报）"],
                            value="均衡 5% FPR（推荐）",
                            label="鉴伪阈值档位",
                        )
                        with gr.Row():
                            t2_run_btn = gr.Button("开始 1:N 溯源检索", variant="primary")
                            t2_refresh_btn = gr.Button("刷新人物库 (热加载)")
                        t2_demo_btn = gr.Button("一键测试：Celeb-DF-v2 明星换脸溯源示例 (案例4)")
                        t2_gallery_info = gr.Markdown(value="内置名单库目录：`gallery/`（支持热加载，点击刷新或开始检索即自动读取）")
                    with gr.Column(scale=6):
                        t2_vid_out = gr.Video(label="全员鉴伪定位视频")
                        t2_res_html = gr.HTML(label="Top-3 疑似被冒用人物名单、相似度及出现时段")
                        t2_thumbs = gr.Gallery(label="Top-3 匹配人物参考照对照", columns=3, height=220)

                t2_refresh_btn.click(lambda: list_gallery_summary(True), outputs=[t2_gallery_info])
                t2_run_btn.click(run_gallery_attribution, inputs=[t2_vid_in, t2_mode], outputs=[t2_vid_out, t2_res_html, t2_thumbs])
                t2_demo_btn.click(lambda m: run_preset_attribution("case_4", m), inputs=[t2_mode], outputs=[t2_vid_out, t2_res_html, t2_thumbs])

            with gr.Tab("Tab 3 · 双分支级联肖像维权筛查（全画面 AI 检测 + 实拍换脸定位）", id="tab3"):
                with gr.Row():
                    with gr.Column(scale=4):
                        t3_vid_in = gr.Video(label="① 上传待筛查候选视频", sources=["upload"])
                        t3_ref_in = gr.File(
                            label="② 上传受保护目标人物参考照（1~3 张，用于 Step 1 目标召回与 Branch B 维权）",
                            file_count="multiple",
                            file_types=["image"],
                        )
                        t3_mode = gr.Radio(
                            choices=["均衡 5% FPR（推荐）", "严格 1% FPR（低误报）"],
                            value="均衡 5% FPR（推荐）",
                            label="③ Branch B 误报控制档位（Branch A 全画面 AI 原始阈值 0.50 / 5% FPR 标定阈值 0.9964）",
                        )
                        t3_run_btn = gr.Button("执行双分支级联筛查", variant="primary")

                        gr.Markdown("### ④ 双分支级联实测演示（组员 AIGC 样例 + 本组实拍换脸样例）")
                        with gr.Row():
                            c_mv1_btn = gr.Button("🔴 AIGC 路由拦截：《Uptown Funk》AI MV (0.986)")
                            c_mv2_btn = gr.Button("🔴 AIGC 路由拦截：《晚安大小姐》AI MV (0.881)")
                        with gr.Row():
                            c_real_btn = gr.Button("🟢 真人实拍放行：黄仁勋 GTC 现场录像 (0.011)")
                            c_swap2_btn = gr.Button("🔴 实拍局部混剪互补：42s 混剪定位 (Case 2)")
                        with gr.Row():
                            c_swap1_btn = gr.Button("🔴 演播室多人局部换脸 + 路人抑制 (Case 1)")
                            c_swap3_btn = gr.Button("🔴 未见高保真 FaceShifter 级联捕获 (Case 3)")

                    with gr.Column(scale=6):
                        default_t3_card, _, default_t3_tl, default_t3_hm = load_cascade_showcase("case_2", "均衡 5% FPR（推荐）")
                        t3_card_out = gr.HTML(value=default_t3_card, label="① 双分支级联判定路径与侵权证据卡片")
                        t3_vid_out = gr.Video(label="② Branch B 实拍换脸分级标注视频（若进入实拍换脸分支）")
                        with gr.Row():
                            t3_tl_out = gr.Image(value=default_t3_tl, label="③ 时序风险定位折线图", type="filepath")
                            t3_hm_out = gr.Image(value=default_t3_hm, label="④ 关键伪造帧异常热力图", type="filepath")

                outputs_t3 = [t3_card_out, t3_vid_out, t3_tl_out, t3_hm_out]
                t3_run_btn.click(run_live_cascade_screening, inputs=[t3_vid_in, t3_ref_in, t3_mode], outputs=outputs_t3)
                c_mv1_btn.click(lambda m: load_cascade_showcase("bili_uptown_funk_aigc", m), inputs=[t3_mode], outputs=outputs_t3)
                c_mv2_btn.click(lambda m: load_cascade_showcase("bili_goodnight_ojosama_aigc", m), inputs=[t3_mode], outputs=outputs_t3)
                c_real_btn.click(lambda m: load_cascade_showcase("nvidia_jensen_real_control", m), inputs=[t3_mode], outputs=outputs_t3)
                c_swap2_btn.click(lambda m: load_cascade_showcase("case_2", m), inputs=[t3_mode], outputs=outputs_t3)
                c_swap1_btn.click(lambda m: load_cascade_showcase("case_1", m), inputs=[t3_mode], outputs=outputs_t3)
                c_swap3_btn.click(lambda m: load_cascade_showcase("case_3", m), inputs=[t3_mode], outputs=outputs_t3)

    return demo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    p.add_argument("--selected-tab", type=str, default="tab1")
    args = p.parse_args()
    app = build_app(selected_tab=args.selected_tab)
    app.launch(server_name=args.host, server_port=args.port, share=args.share, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
