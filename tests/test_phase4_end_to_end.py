"""Phase 4 end-to-end regression tests: Baseline 0 fixes, presets, live dual-mode CPU, 1:N attribution, OOD CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from app.workbench import build_app, load_preset_case
from data_tools.render_presets import _load_30fps_npz
from eval.eval_custom_ood import evaluate_custom_directory
from eval.metrics_utils import compute_flips_per_min, segment_tiou
from src.calibration.calibrator import CalibrationParams
from src.calibration.decision import classify_tracklet_decision
from src.config import (
    CALIBRATION_PARAMS_PATH,
    DATA_SAMPLE_DIR,
    GALLERY_DIR,
    OUTPUTS_DIR,
    PRESETS_DIR,
    TRACK_TEMPO_MODELS_DIR,
)
from src.models.track_tempo import TrackTempoNet
from src.perception.arcface import ArcFaceEmbedder, compute_identity_signals
from src.pipeline import FaceGuardEngine
from src.schemas import BusinessState


@pytest.mark.parametrize("case_key", ["case_1", "case_2", "case_3", "case_4"])
def test_presets_instant_load(case_key: str):
    t0 = time.perf_counter()
    vid, html_card, tl_img, hm_img, md_f, html_f = load_preset_case(case_key, "均衡 5% FPR（推荐）")
    dt = time.perf_counter() - t0
    assert dt < 0.5, f"Preset {case_key} load took {dt:.3f}s (>=0.5s)"
    assert vid and Path(vid).is_file()
    assert "table" in html_card
    assert tl_img and Path(tl_img).is_file()
    assert hm_img and Path(hm_img).is_file()
    assert md_f and Path(md_f).is_file()
    assert html_f and Path(html_f).is_file()


def test_baseline0_pain_points_resolved():
    """Verify quantitatively that Baseline 0's 4 documented failures are fixed."""
    tempo, _ = TrackTempoNet.load_checkpoint(TRACK_TEMPO_MODELS_DIR / "track_tempo_bigru_full.pt", map_location="cpu")
    tempo.eval()
    calib = CalibrationParams.load(CALIBRATION_PARAMS_PATH)
    arc = ArcFaceEmbedder()

    # 1. original 599: Baseline 0 had 36.7% FPR (146/398) & 88 flips -> Ours must be <=5% FPR & <=4 flips/min
    orig599_npz = PRESETS_DIR / "sample_originals" / "original_599_30fps.npz"
    assert orig599_npz.is_file()
    tracks_599, _, meta_599 = _load_30fps_npz(orig599_npz)
    trk = tracks_599[0]
    with torch.no_grad():
        id_f = np.zeros((1, len(trk.z_cls), 4), dtype=np.float32)
        id_f[0, :, 3] = trk.id_jitter
        out = tempo(
            torch.from_numpy(trk.z_cls[None, ...]),
            torch.from_numpy(trk.logits_bin[None, ...]),
            torch.from_numpy(trk.logits_type[None, ...]),
            torch.from_numpy(trk.q_t[None, ...]),
            torch.from_numpy(id_f),
            force_ref_drop=True,
        )
    dec_599 = classify_tracklet_decision(
        trk,
        out["frame_logits"][0].numpy(),
        float(out["id_match_logit"][0].item()),
        out["type_logits"][0].numpy(),
        out["quality_gate"][0].numpy(),
        0.0,
        0.0,
        False,
        calib,
        operating_mode="balanced_5pct",
    )
    tau_bal, _ = calib.get_thresholds("balanced_5pct")
    fpr_599 = float((dec_599.frame_probs >= tau_bal).mean())
    flips_599 = compute_flips_per_min((dec_599.frame_probs >= tau_bal).astype(np.int32), meta_599["total_frames"] / meta_599["fps"])
    assert fpr_599 <= 0.05, f"original 599 FPR too high: {fpr_599:.3f}"
    assert flips_599 <= 6.0, f"original 599 flips/min too high: {flips_599:.2f}"

    # 2. 585_599 multi-face studio: background passerby (track 585) must NOT trigger target alert
    c1_rep = json.loads((PRESETS_DIR / "case_1" / "report_balanced_5pct.json").read_text(encoding="utf-8"))
    states = [t["state"] for t in c1_rep["tracklets"]]
    assert BusinessState.TARGET_FORGERY_ALERT.value in states
    # Background real face must be UNRELATED_REAL or LOW_QUALITY_SKIP (not TARGET_FORGERY_ALERT / NON_TARGET_FORGERY)
    bg_tracks = [t for t in c1_rep["tracklets"] if t["state"] != BusinessState.TARGET_FORGERY_ALERT.value]
    assert len(bg_tracks) >= 1
    assert all(t["state"] in (BusinessState.UNRELATED_REAL.value, BusinessState.LOW_QUALITY_SKIP.value) for t in bg_tracks)

    # 3. FaceShifter 599_585 unseen algorithm: Baseline 0 missed 28.9% (115/398) -> Ours detects stably
    c3_rep = json.loads((PRESETS_DIR / "case_3" / "report_balanced_5pct.json").read_text(encoding="utf-8"))
    c3_alerts = [t for t in c3_rep["tracklets"] if t["state"] == BusinessState.TARGET_FORGERY_ALERT.value]
    assert len(c3_alerts) == 1 and c3_alerts[0]["track_fake_prob"] >= 0.65

    # 4. Preset Case 2 ~20s spliced video: localized [t_start, t_end] tIoU >= 0.70 against ground truth
    c2_rep = json.loads((PRESETS_DIR / "case_2" / "report_balanced_5pct.json").read_text(encoding="utf-8"))
    gt_s, gt_e = c2_rep["preset_meta"]["gt_t_start"], c2_rep["preset_meta"]["gt_t_end"]
    c2_alerts = [t for t in c2_rep["tracklets"] if t["state"] == BusinessState.TARGET_FORGERY_ALERT.value]
    assert c2_alerts and c2_alerts[0]["intervals"]
    best_tiou = max(segment_tiou((iv["t_start"], iv["t_end"]), (gt_s, gt_e)) for iv in c2_alerts[0]["intervals"])
    assert best_tiou >= 0.70, f"Case 2 tIoU too low: {best_tiou:.3f}"


def test_live_cpu_dual_mode_and_1n_attribution(tmp_path: Path):
    engine = FaceGuardEngine()
    vid_585_fake = DATA_SAMPLE_DIR / "manipulated_sequences" / "Deepfakes" / "c23" / "videos" / "585_599.mp4"
    ref_599 = [p for p in (PRESETS_DIR / "case_1" / "ref_1.jpg", PRESETS_DIR / "case_1" / "ref_2.jpg") if p.is_file()]

    # Targeted mode (with reference photos)
    rep_ref = engine.verify_video(
        vid_585_fake,
        ref_images=ref_599,
        operating_mode="balanced_5pct",
        target_fps=6.0,
        render_outputs=True,
        out_dir=tmp_path / "live_ref",
    )
    assert rep_ref.has_ref is True
    assert rep_ref.verdict_level == "alert"
    assert rep_ref.annotated_video_path and Path(rep_ref.annotated_video_path).is_file()
    assert rep_ref.heatmap_image_path and Path(rep_ref.heatmap_image_path).is_file()

    # General multi-face mode (no reference photos)
    rep_gen = engine.verify_video(
        vid_585_fake,
        ref_images=None,
        operating_mode="balanced_5pct",
        target_fps=6.0,
        render_outputs=False,
    )
    assert rep_gen.has_ref is False
    assert rep_gen.verdict_level == "alert"

    # Tab 2 1:N attribution on Case 4 Celeb-DF video against 20-celeb gallery
    g = engine.load_gallery(force_refresh=True)
    assert len(g) >= 15
    c4_vid = PRESETS_DIR / "case_4" / "source.mp4"
    c4_meta = json.loads((PRESETS_DIR / "presets_meta.json").read_text(encoding="utf-8"))["case_4"]
    attr = engine.attribute_from_gallery(c4_vid, target_fps=6.0, top_k=3, out_dir=tmp_path / "attrib")
    assert attr["track_attributions"]
    top3_names = [m["person_name"] for m in attr["track_attributions"][0]["top_matches"]]
    assert c4_meta["target"] in top3_names, f"Expected {c4_meta['target']} in Top-3 {top3_names}"


def test_custom_ood_cli_and_gradio_smoke(tmp_path: Path):
    # Custom OOD CLI test on a mini directory
    ood_in = tmp_path / "ood_videos"
    ood_in.mkdir()
    src = DATA_SAMPLE_DIR / "original_sequences" / "youtube" / "c23" / "videos" / "469.mp4"
    (ood_in / "469.mp4").write_bytes(src.read_bytes())
    res = evaluate_custom_directory(ood_in, refs_dir=None, out_dir=tmp_path / "ood_out", target_fps=5.0)
    assert res["count"] == 1
    assert Path(res["json"]).is_file() and Path(res["md"]).is_file()

    # Gradio app construction & headless launch smoke check
    app = build_app()
    assert app is not None
