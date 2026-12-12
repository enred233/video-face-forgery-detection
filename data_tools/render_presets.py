"""Pre-render all 4 defense preset cases at 30fps using calibrated TrackTempoNet for <0.5s UI loading."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from src.calibration.calibrator import CalibrationParams
from src.calibration.decision import classify_tracklet_decision, summarize_video_verdict
from src.config import CALIBRATION_PARAMS_PATH, DATA_SAMPLE_DIR, PRESETS_DIR, TRACK_TEMPO_MODELS_DIR
from src.env_config import PROJECT_ROOT
from src.models.track_tempo import TrackTempoNet
from src.perception.arcface import ArcFaceEmbedder, compute_identity_signals, l2_normalize
from src.render import export_verification_report, render_annotated_video, render_timeline_comparison_plot
from src.schemas import BusinessState, TrackletFeatures


def _to_portable_path(path: Path) -> str:
    """Convert path under PROJECT_ROOT to a portable POSIX relative string."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _load_30fps_npz(npz_path: Path) -> tuple[list[TrackletFeatures], np.ndarray, np.ndarray, dict[str, Any]]:
    with np.load(npz_path, allow_pickle=False) as d:
        fps = float(d["fps"])
        total_frames = int(d["total_frames"])
        fi = d["frame_indices"].astype(np.int32)
        bboxes = d["bboxes"].astype(np.float32)
        q_t = d["q_t"].astype(np.float32)
        e_t = d["e_t"].astype(np.float32)
        z_cls = d["z_cls"].astype(np.float32)
        logits_bin = d["logits_bin"].astype(np.float32)
        logits_type = d["logits_type"].astype(np.float32)
        b4_probs = d["b4_probs"].astype(np.float32)
        tids = d["track_ids"].astype(np.int32)

    tracklets: list[TrackletFeatures] = []
    b4_by_tid: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for tid in np.unique(tids):
        sel = np.where(tids == tid)[0]
        if len(sel) < 3:
            continue
        order = np.argsort(fi[sel])
        sel = sel[order]
        t_fi = fi[sel]
        t_ts = (t_fi / max(fps, 1.0)).astype(np.float32)
        t_e = l2_normalize(e_t[sel], axis=-1)
        id_sig = compute_identity_signals(t_e, None)
        e_mean = l2_normalize(t_e.mean(axis=0, keepdims=True), axis=-1)[0]
        tf = TrackletFeatures(
            track_id=int(tid),
            video_id=npz_path.parent.name,
            fps=fps,
            total_video_frames=total_frames,
            frame_indices=t_fi,
            timestamps_sec=t_ts,
            bboxes_xywh=bboxes[sel],
            min_sides_px=np.minimum(bboxes[sel, 2], bboxes[sel, 3]).astype(np.float32),
            q_t=q_t[sel],
            z_cls=z_cls[sel],
            logits_bin=logits_bin[sel],
            logits_type=logits_type[sel],
            id_jitter=id_sig[:, 3],
            e_t=t_e,
            e_mean=e_mean,
        )
        tracklets.append(tf)
        b4_by_tid[int(tid)] = (t_ts, b4_probs[sel])

    tracklets.sort(key=lambda x: len(x.frame_indices), reverse=True)
    return tracklets, b4_by_tid, {"fps": fps, "total_frames": total_frames}


@torch.inference_mode()
def render_all_presets(
    presets_dir: Path = PRESETS_DIR,
    ckpt_path: Path = TRACK_TEMPO_MODELS_DIR / "track_tempo_bigru_full.pt",
    calib_path: Path = CALIBRATION_PARAMS_PATH,
) -> dict[str, Any]:
    meta_file = presets_dir / "presets_meta.json"
    if not meta_file.is_file():
        raise FileNotFoundError(f"Missing {meta_file}")
    presets_meta = json.loads(meta_file.read_text(encoding="utf-8"))

    tempo, _ = TrackTempoNet.load_checkpoint(ckpt_path, map_location="cpu")
    tempo.eval()
    calib = CalibrationParams.load(calib_path)
    arc = ArcFaceEmbedder()

    summary: dict[str, Any] = {}
    for case_key, info in presets_meta.items():
        case_dir = presets_dir / case_key
        npz_p = case_dir / "features_30fps.npz"
        if not npz_p.is_file():
            continue

        # Locate source video
        src_vid = case_dir / "source.mp4"
        if not src_vid.is_file():
            src_vid = Path(info["local_video_rel"])
        if not src_vid.is_file():
            continue

        use_ref = bool(info.get("use_ref", True))
        refs = [p for p in (case_dir / "ref_1.jpg", case_dir / "ref_2.jpg") if p.is_file()] if use_ref else []
        ref_bank = arc.extract_reference_bank(refs) if refs else None
        has_ref = bool(ref_bank is not None and len(ref_bank) > 0)

        tracklets, b4_by_tid, vmeta = _load_30fps_npz(npz_p)

        # Build side-by-side peak face + heatmap image if precomputed on cloud
        peak_face = case_dir / "peak_face_224.png"
        hm_overlay = case_dir / "heatmap_overlay.png"
        hm_pair_path = case_dir / "peak_heatmap_pair.png"
        if peak_face.is_file() and hm_overlay.is_file():
            img1 = cv2.imdecode(np.fromfile(str(peak_face), dtype=np.uint8), cv2.IMREAD_COLOR)
            img2 = cv2.imdecode(np.fromfile(str(hm_overlay), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img1 is not None and img2 is not None:
                ok, enc = cv2.imencode(".png", np.hstack([img1, img2]))
                if ok:
                    hm_pair_path.write_bytes(enc.tobytes())

        case_reports = {}
        for mode in ("balanced_5pct", "strict_1pct"):
            decisions = []
            for trk in tracklets:
                id_feats = compute_identity_signals(trk.e_t, ref_bank if has_ref else None)
                out = tempo(
                    torch.from_numpy(trk.z_cls[None, ...]),
                    torch.from_numpy(trk.logits_bin[None, ...]),
                    torch.from_numpy(trk.logits_type[None, ...]),
                    torch.from_numpy(trk.q_t[None, ...]),
                    torch.from_numpy(id_feats[None, ...]),
                    force_ref_drop=not has_ref,
                )
                dec = classify_tracklet_decision(
                    track=trk,
                    frame_logits=out["frame_logits"][0].numpy(),
                    id_match_logit=float(out["id_match_logit"][0].item()),
                    type_logits=out["type_logits"][0].numpy(),
                    quality_gate=out["quality_gate"][0].numpy(),
                    id_cos_mean=float(id_feats[:, 0].mean()) if has_ref else 0.0,
                    id_cos_max=float(id_feats[:, 1].max()) if has_ref else 0.0,
                    has_ref=has_ref,
                    calib=calib,
                    operating_mode=mode,
                )
                decisions.append(dec)

            report = summarize_video_verdict(
                video_path=str(src_vid),
                video_name=src_vid.name,
                fps=vmeta["fps"],
                total_frames=vmeta["total_frames"],
                has_ref=has_ref,
                operating_mode=mode,
                decisions=decisions,
            )

            # Pick primary tracklet's B4 baseline curve for timeline overlay
            alerts = [d for d in decisions if d.state == BusinessState.TARGET_FORGERY_ALERT]
            prim = max(alerts, key=lambda d: d.track_fake_prob) if alerts else max(decisions, key=lambda d: len(d.frame_indices))
            b4_ts, b4_p = b4_by_tid.get(prim.track_id, (None, None))

            ann_mp4 = render_annotated_video(src_vid, decisions, case_dir / f"annotated_{mode}.mp4")
            tau_high, _ = calib.get_thresholds(mode)
            tl_png = render_timeline_comparison_plot(
                decisions,
                case_dir / f"timeline_{mode}.png",
                tau_high=tau_high,
                baseline_b4_ts=b4_ts,
                baseline_b4_probs=b4_p,
                title=f"{info['title']} — 时间轴风险对比",
            )
            report.annotated_video_path = _to_portable_path(ann_mp4)
            report.timeline_plot_path = _to_portable_path(tl_png)
            report.heatmap_image_path = _to_portable_path(hm_pair_path) if hm_pair_path.is_file() else None
            md_p, html_p = export_verification_report(
                report,
                case_dir / f"report_{mode}.md",
                case_dir / f"report_{mode}.html",
            )
            report.report_md_path = _to_portable_path(md_p)
            report.report_html_path = _to_portable_path(html_p)
            d_dict = report.to_dict()
            d_dict["preset_meta"] = info
            (case_dir / f"report_{mode}.json").write_text(
                json.dumps(d_dict, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            case_reports[mode] = d_dict
            print(f"[preset] Rendered {case_key} ({mode}): {report.headline_verdict}", flush=True)
        summary[case_key] = case_reports
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--presets-dir", type=Path, default=PRESETS_DIR)
    p.add_argument("--ckpt", type=Path, default=TRACK_TEMPO_MODELS_DIR / "track_tempo_bigru_full.pt")
    p.add_argument("--calib", type=Path, default=CALIBRATION_PARAMS_PATH)
    args = p.parse_args()
    render_all_presets(args.presets_dir, args.ckpt, args.calib)


if __name__ == "__main__":
    main()
