"""Clean video overlay renderer, timeline comparison plotter, and MD/HTML report exporter."""

from __future__ import annotations

import base64
import html
import math
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import get_cjk_font_path, get_ffmpeg_executable
from .perception.tracker import interpolate_track_to_all_frames
from .schemas import STATE_DISPLAY_META, BusinessState, TrackletDecision, VideoVerificationReport


@lru_cache(maxsize=16)
def _pil_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = get_cjk_font_path(bold=bold)
    if path:
        return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _setup_mpl_cjk() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
        "axes.unicode_minus": False,
    })


def _draw_pill_label(
    im: Image.Image,
    box_xyxy: tuple[int, int, int, int],
    text: str,
    color_hex: str,
    subtle: bool = False,
) -> None:
    x1, y1, x2, y2 = box_xyxy
    tw, th = im.size
    font = _pil_font(15 if not subtle else 13, bold=not subtle)
    draw = ImageDraw.Draw(im)
    text_w = int(math.ceil(draw.textlength(text, font=font)))
    pw = text_w + 14
    ph = 24 if not subtle else 20

    lx = max(0, min(tw - pw, x1))
    ly = y1 - ph - 2 if y1 >= ph + 2 else min(th - ph, y2 + 2)

    bg_fill = "#111827" if not subtle else "#374151"
    draw.rounded_rectangle((lx, ly, lx + pw, ly + ph), radius=4, fill=bg_fill, outline=color_hex, width=1)
    draw.text((lx + 7, ly + ph // 2), text, font=font, fill="#F8FAFC" if not subtle else "#E5E7EB", anchor="lm")


def render_annotated_video(
    video_path: Path | str,
    decisions: list[TrackletDecision],
    out_mp4: Path | str,
    max_width: int = 1280,
) -> Path:
    """Render clean graded bounding boxes + compact status pills onto video (no bottom ECG)."""
    ffmpeg_exe = get_ffmpeg_executable()
    if not ffmpeg_exe:
        raise RuntimeError("H.264 ffmpeg executable not found.")

    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.mp4")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open {video_path}")
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    scale = min(1.0, float(max_width) / max(src_w, 1))
    # H.264 yuv420p requires even width & height
    out_w = max(2, int(round(src_w * scale)) // 2 * 2)
    out_h = max(2, int(round(src_h * scale)) // 2 * 2)
    sx, sy = out_w / float(max(src_w, 1)), out_h / float(max(src_h, 1))

    # Pre-interpolate all tracklets across dense frame indices
    max_gap = max(int(round(fps * 0.6)), 10)
    dense_tracks: list[tuple[TrackletDecision, dict[int, tuple[np.ndarray, float]]]] = []
    for dec in decisions:
        dense = interpolate_track_to_all_frames(
            dec.frame_indices,
            dec.bboxes_xywh,
            dec.frame_probs,
            total_frames=max(total_frames, int(dec.frame_indices.max()) + 1 if len(dec.frame_indices) else 1),
            max_gap_frames=max_gap,
        )
        dense_tracks.append((dec, dense))

    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{fps:.3f}",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        fidx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if (out_w, out_h) != (src_w, src_h):
                frame_bgr = cv2.resize(frame_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
            im = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(im)

            for dec, dense in dense_tracks:
                if fidx not in dense:
                    continue
                bbox, prob = dense[fidx]
                x, y, bw, bh = [float(v) for v in bbox]
                x1 = max(0, min(out_w - 1, int(round(x * sx))))
                y1 = max(0, min(out_h - 1, int(round(y * sy))))
                x2 = max(x1 + 2, min(out_w - 1, int(round((x + bw) * sx))))
                y2 = max(y1 + 2, min(out_h - 1, int(round((y + bh) * sy))))

                meta = STATE_DISPLAY_META[dec.state]
                color_hex = meta["hex"]
                subtle = dec.state in (BusinessState.UNRELATED_REAL, BusinessState.LOW_QUALITY_SKIP)
                width = 1 if subtle else 3

                draw.rectangle((x1, y1, x2, y2), outline=color_hex, width=width)
                if dec.has_ref:
                    if dec.state == BusinessState.TARGET_FORGERY_ALERT:
                        tag = f"肖像侵权 {prob:.2f}"
                    elif dec.state == BusinessState.TARGET_REAL:
                        tag = f"本人·真实 {prob:.2f}"
                    elif dec.state == BusinessState.NON_TARGET_FORGERY:
                        tag = f"非目标伪造 {prob:.2f}"
                    else:
                        tag = meta["zh"]
                else:
                    if dec.state == BusinessState.TARGET_FORGERY_ALERT:
                        tag = f"AI伪造 {prob:.2f}"
                    elif dec.state == BusinessState.TARGET_REAL:
                        tag = f"真实 {prob:.2f}"
                    else:
                        tag = meta["general_zh"]

                _draw_pill_label(im, (x1, y1, x2, y2), tag, color_hex, subtle=subtle)

            proc.stdin.write(im.tobytes())
            fidx += 1

        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg encoding failed for {out_path}")
        tmp_path.replace(out_path)
    finally:
        cap.release()
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
        tmp_path.unlink(missing_ok=True)
    return out_path


def render_timeline_comparison_plot(
    decisions: list[TrackletDecision],
    out_png: Path | str,
    tau_high: float = 0.50,
    baseline_b4_ts: Optional[np.ndarray] = None,
    baseline_b4_probs: Optional[np.ndarray] = None,
    title: str = "时间轴伪造风险对比（红实线：本系统平滑定位 vs 灰虚线：旧基线单帧闪烁）",
) -> Path:
    """Plot smoothed TrackTempoNet risk curve against raw B4 (or unsmoothed static) baseline."""
    _setup_mpl_cjk()
    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10.5, 3.6), dpi=150)

    # Choose primary foreground tracklet (prioritize alert > non_target_forgery > longest)
    primary = None
    if decisions:
        alerts = [d for d in decisions if d.state == BusinessState.TARGET_FORGERY_ALERT]
        if alerts:
            primary = max(alerts, key=lambda d: d.track_fake_prob)
        else:
            primary = max(decisions, key=lambda d: len(d.frame_indices))

    if primary is not None and len(primary.timestamps_sec) > 0:
        ts = primary.timestamps_sec
        if baseline_b4_ts is not None and baseline_b4_probs is not None and len(baseline_b4_ts) > 0:
            ax.plot(
                baseline_b4_ts,
                baseline_b4_probs,
                color="#94A3B8",
                linestyle="--",
                linewidth=1.3,
                alpha=0.85,
                label="Baseline 0 (B4 单帧原始曲线)",
            )
        else:
            ax.plot(
                ts,
                primary.raw_frame_probs,
                color="#94A3B8",
                linestyle="--",
                linewidth=1.3,
                alpha=0.85,
                label="单帧未平滑基准曲线",
            )

        ax.plot(
            ts,
            primary.frame_probs,
            color="#E63946",
            linestyle="-",
            linewidth=2.4,
            label=f"本系统 TrackTempoNet 定位曲线 (轨迹 #{primary.track_id})",
        )

        for idx_iv, iv in enumerate(primary.intervals):
            ax.axvspan(
                iv.t_start,
                iv.t_end,
                color="#E63946",
                alpha=0.16,
                label="检出可疑篡改时段" if idx_iv == 0 else None,
            )

    ax.axhline(tau_high, color="#F59E0B", linestyle=":", linewidth=1.4, label=f"告警阈值 τ={tau_high:.2f}")
    ax.set_ylim(-0.04, 1.06)
    ax.set_xlabel("视频时间 (秒)")
    ax.set_ylabel("伪造风险概率")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.28)
    ax.legend(loc="upper right", fontsize=8.5, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def _img_to_b64(path: Optional[str | Path]) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.is_file():
        return ""
    return base64.b64encode(p.read_bytes()).decode("ascii")


def export_verification_report(
    report: VideoVerificationReport,
    out_md: Path | str,
    out_html: Path | str,
) -> tuple[Path, Path]:
    """Export concise Markdown & standalone HTML verification reports."""
    md_path = Path(out_md)
    html_path = Path(out_html)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.parent.mkdir(parents=True, exist_ok=True)

    mode_zh = "定向肖像维权模式（含参考照）" if report.has_ref else "全员通用多脸鉴伪模式（无参考照）"
    thr_zh = "严格档 (FPR ≤ 1%)" if report.operating_mode == "strict_1pct" else "均衡档 (FPR ≤ 5%)"

    lines = [
        f"# FaceGuard 视频肖像侵权与真伪核验报告",
        "",
        f"- **核验视频**：`{report.video_name}`（时长 `{report.duration_sec:.2f}s`，`{report.fps:.1f} fps`，`{report.total_frames}` 帧）",
        f"- **工作模式**：{mode_zh} | **误报控制**：{thr_zh}",
        f"- **核心鉴定结论**：{report.headline_verdict}",
        "",
        "## 轨迹级检测详情",
        "",
        "| 轨迹 ID | 业务状态 | 伪造概率 | 身份匹配概率 | 篡改倾向 | 可疑时间段 | 低质免判占比 |",
        "| ---: | --- | ---: | ---: | --- | --- | ---: |",
    ]
    for trk in report.tracklets:
        s = trk.to_summary_dict()
        ivs = ", ".join(f"{iv['t_start']:.1f}s–{iv['t_end']:.1f}s" for iv in s["intervals"]) or "—"
        id_str = f"{s['id_match_prob']:.3f} (cos={s['id_cosine_mean']:.2f})" if report.has_ref else "—"
        lines.append(
            f"| #{s['track_id']} | {s['state_label']} | {s['track_fake_prob']:.3f} | {id_str} | "
            f"`{s['forgery_subtype']}` | {ivs} | {s['abstain_ratio']:.1%} |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tl_b64 = _img_to_b64(report.timeline_plot_path)
    hm_b64 = _img_to_b64(report.heatmap_image_path)
    tl_html = f'<img src="data:image/png;base64,{tl_b64}" style="max-width:100%;border-radius:8px;">' if tl_b64 else ""
    hm_html = f'<img src="data:image/png;base64,{hm_b64}" style="max-width:260px;border-radius:8px;">' if hm_b64 else ""

    rows_html = ""
    for trk in report.tracklets:
        s = trk.to_summary_dict()
        ivs = ", ".join(f"{iv['t_start']:.1f}s–{iv['t_end']:.1f}s" for iv in s["intervals"]) or "—"
        id_str = f"{s['id_match_prob']:.3f}" if report.has_ref else "—"
        rows_html += (
            f"<tr><td>#{s['track_id']}</td><td>{html.escape(s['state_label'])}</td>"
            f"<td>{s['track_fake_prob']:.3f}</td><td>{id_str}</td>"
            f"<td>{html.escape(s['forgery_subtype'])}</td><td>{html.escape(ivs)}</td>"
            f"<td>{s['abstain_ratio']:.1%}</td></tr>\n"
        )

    doc_html = f"""<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>FaceGuard 核验报告 - {html.escape(report.video_name)}</title>
<style>
body{{font-family:'Microsoft YaHei',system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#0f172a;background:#f8fafc}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:18px;margin-bottom:16px;box-shadow:0 1px 3px rgba(0,0,0,.04)}}
table{{width:100%;border-collapse:collapse;font-size:14px}}
th,td{{border-bottom:1px solid #e2e8f0;padding:8px 10px;text-align:left}}
th{{background:#f1f5f9}}
</style></head>
<body>
<div class="card">
  <h2>FaceGuard 视频肖像侵权与真伪核验报告</h2>
  <p><b>视频文件：</b>{html.escape(report.video_name)}（{report.duration_sec:.2f}s / {report.fps:.1f}fps）</p>
  <p><b>模式：</b>{html.escape(mode_zh)} | <b>档位：</b>{html.escape(thr_zh)}</p>
  <p style="font-size:16px;padding:10px;background:#f1f5f9;border-radius:6px"><b>结论：</b>{html.escape(report.headline_verdict)}</p>
</div>
<div class="card">
  <h3>轨迹检测详情</h3>
  <table><thead><tr><th>ID</th><th>状态</th><th>伪造概率</th><th>身份匹配</th><th>类型</th><th>可疑时段</th><th>低质免判</th></tr></thead>
  <tbody>{rows_html}</tbody></table>
</div>
<div class="card"><h3>时间轴风险对比</h3>{tl_html}</div>
<div class="card"><h3>关键证据帧空间异常热力图</h3>{hm_html}</div>
</body></html>"""
    html_path.write_text(doc_html, encoding="utf-8")
    return md_path, html_path
