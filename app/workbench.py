"""FaceGuard Dual-Tab Gradio Workbench: Tab 1 Portrait Verification & Tab 2 1:N Attribution."""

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

from src.config import GALLERY_DIR, PRESETS_DIR
from src.pipeline import FaceGuardEngine

_ENGINE: Optional[FaceGuardEngine] = None


def get_engine() -> FaceGuardEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = FaceGuardEngine()
    return _ENGINE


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


def run_live_verification(video_file, ref_files, mode_choice: str):
    if not video_file:
        return None, "<p style='color:#DC2626'>请先上传待核查视频，或点击左侧预设答辩案例按钮。</p>", None, None, None, None
    mode = "strict_1pct" if "1%" in mode_choice else "balanced_5pct"
    refs = []
    if ref_files:
        for rf in ref_files[:3]:
            if isinstance(rf, str):
                refs.append(rf)
            elif hasattr(rf, "name"):
                refs.append(rf.name)
            elif isinstance(rf, tuple) and len(rf) >= 1:
                refs.append(rf[0])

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


def build_app() -> gr.Blocks:
    with gr.Blocks(title="FaceGuard · 特定人物肖像侵权检测与时序定位工作台") as demo:
        gr.Markdown(
            "# FaceGuard · 视频肖像侵权检测与可疑时段定位工作台\n"
            "联合 **GenD-CLIP (LayerNorm-Tuning + 超球面度量学习)**、**ArcFace 身份锚点** 与 **TrackTempoNet 画质门控时序定位网络**。"
        )

        with gr.Tabs():
            with gr.Tab("Tab 1 · 特定人物肖像维权与视频真伪核查"):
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
                            label="③ 误报控制档位（Neyman-Pearson 标定）",
                        )
                        run_btn = gr.Button("开始核查分析", variant="primary")

                        gr.Markdown("### ④ 一键秒开预设答辩案例（0.5s 预缓存加载）")
                        with gr.Row():
                            p1_btn = gr.Button("案例1：演播室多人消路人误报 (585_599)")
                            p2_btn = gr.Button("案例2：20秒真视频局部换脸混剪定位")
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

            with gr.Tab("Tab 2 · 内置人物库 1:N 换脸溯源（到底盗用了谁的脸？）"):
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
                        t2_gallery_info = gr.Markdown(value=f"内置名单库目录：`{GALLERY_DIR}`（点击刷新或开始检索即自动热加载）")
                    with gr.Column(scale=6):
                        t2_vid_out = gr.Video(label="全员鉴伪定位视频")
                        t2_res_html = gr.HTML(label="Top-3 疑似被冒用人物名单、相似度及出现时段")
                        t2_thumbs = gr.Gallery(label="Top-3 匹配人物参考照对照", columns=3, height=220)

                t2_refresh_btn.click(lambda: list_gallery_summary(True), outputs=[t2_gallery_info])
                t2_run_btn.click(run_gallery_attribution, inputs=[t2_vid_in, t2_mode], outputs=[t2_vid_out, t2_res_html, t2_thumbs])
                t2_demo_btn.click(lambda m: run_preset_attribution("case_4", m), inputs=[t2_mode], outputs=[t2_vid_out, t2_res_html, t2_thumbs])

    return demo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    args = p.parse_args()
    app = build_app()
    app.launch(server_name=args.host, server_port=args.port, share=args.share, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
