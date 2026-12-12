"""Experiment 5 CLI: Batch OOD evaluation interface for self-recorded / FaceFusion / LivePortrait videos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from src.config import OUTPUTS_DIR
from src.pipeline import FaceGuardEngine


def evaluate_custom_directory(
    videos_dir: Path,
    refs_dir: Optional[Path],
    out_dir: Path,
    operating_mode: str = "balanced_5pct",
    target_fps: float = 8.0,
) -> dict:
    """Evaluate all .mp4/.mov/.avi/.mkv videos in videos_dir with optional reference photos."""
    engine = FaceGuardEngine()
    exts = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    videos = sorted(p for p in videos_dir.rglob("*") if p.suffix.lower() in exts)
    if not videos:
        raise FileNotFoundError(f"No video files found in {videos_dir}")

    ref_images: list[Path] = []
    if refs_dir is not None and refs_dir.is_dir():
        img_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        ref_images = sorted(p for p in refs_dir.iterdir() if p.suffix.lower() in img_exts)[:3]

    out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    md_lines = [
        "# 域外自制集批量鉴伪与肖像核验报告 (Custom OOD Evaluation)",
        "",
        f"- 待测视频目录：`{videos_dir}`（共 `{len(videos)}` 段）",
        f"- 参考照目录：`{refs_dir if ref_images else '无（全员通用鉴伪模式）'}`",
        f"- 误报控制档位：`{operating_mode}`",
        "",
        "| 视频文件名 | 结论等级 | 核心结论 | 可疑时段 | 最高伪造概率 |",
        "| --- | --- | --- | --- | ---: |",
    ]

    for vid in videos:
        rep = engine.verify_video(
            video_path=vid,
            ref_images=ref_images if ref_images else None,
            operating_mode=operating_mode,
            target_fps=target_fps,
            render_outputs=False,
        )
        d = rep.to_dict()
        reports.append(d)

        intervals = []
        max_p = 0.0
        for trk in d["tracklets"]:
            max_p = max(max_p, float(trk["track_fake_prob"]))
            for iv in trk["intervals"]:
                intervals.append(f"{iv['t_start']:.1f}s-{iv['t_end']:.1f}s")
        iv_str = ", ".join(intervals) if intervals else "—"
        md_lines.append(f"| `{vid.name}` | `{d['verdict_level']}` | {d['headline_verdict']} | {iv_str} | {max_p:.4f} |")

    json_path = out_dir / "custom_ood_results.json"
    md_path = out_dir / "custom_ood_report.md"
    json_path.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[custom_ood] Evaluated {len(reports)} videos -> {json_path} & {md_path}", flush=True)
    return {"count": len(reports), "json": str(json_path), "md": str(md_path), "reports": reports}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--videos-dir", type=Path, required=True, help="Directory of custom test videos")
    p.add_argument("--refs-dir", type=Path, default=None, help="Optional directory containing 1~3 reference photos")
    p.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "exp5_ood_error_analysis" / "custom_run")
    p.add_argument("--mode", choices=["strict_1pct", "balanced_5pct"], default="balanced_5pct")
    p.add_argument("--fps", type=float, default=8.0)
    args = p.parse_args()
    evaluate_custom_directory(args.videos_dir, args.refs_dir, args.out_dir, args.mode, args.fps)


if __name__ == "__main__":
    main()
