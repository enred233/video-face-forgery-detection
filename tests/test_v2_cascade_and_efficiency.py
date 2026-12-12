"""Unit & integration tests for V2 upgrades:
- Dual-branch cascade (`DefakerOne2Router` + `UnifiedPortraitScreeningPipeline` + Tab 3 showcase)
- ONNX INT8 dynamic quantization (`gend_vit_b16_int8.onnx` parity & `FaceGuardEngine(use_int8=True)`)
- Structured pruned `TrackTempoNet` capacity tiers (`hidden_dim=32`, `hidden_dim=16`) & Cloud `L/14` (`z_dim=1024`)
- Statistical fix regressions (interpolated `compute_tpr_at_fpr` tie handling)
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pytest
import torch

from app.workbench import load_cascade_showcase
from eval.metrics_utils import bootstrap_ci, compute_tpr_at_fpr
from src.cascade import (
    DefakerOne2Router,
    DefakerRouterSettings,
    UnifiedPortraitScreeningPipeline,
    conditional_fake_score,
    sample_uniform_indices,
)
from src.cascade.aigc_router import build_sliding_window_plans
from src.config import (
    DATA_SAMPLE_DIR,
    PRESETS_DIR,
    TRACK_TEMPO_MODELS_DIR,
    get_gend_vitb16_int8_onnx_path,
    get_gend_vitb16_onnx_path,
    get_track_tempo_ckpt_path,
)
from src.models.track_tempo import TrackTempoNet
from src.pipeline import FaceGuardEngine, GenDONNXRunner


def test_defaker_router_math_sampling_and_cpu_fallback(tmp_path: Path):
    settings = DefakerRouterSettings()
    settings.validate()

    # Exact conditional probability math check
    s_high = conditional_fake_score(real_logits=[-3.0, -4.0], fake_logits=[3.5, 1.0])
    s_low = conditional_fake_score(real_logits=[4.0, 2.0], fake_logits=[-2.5, -5.0])
    assert 0.99 < s_high <= 1.0
    assert 0.0 <= s_low < 0.01

    # Uniform 2 FPS sampling & 8s/2s sliding windows
    idxs = sample_uniform_indices(total_frames=300, source_fps=30.0, fps=2.0, min_frames=4, max_frames=32)
    assert len(idxs) == 20 and idxs[0] == 0 and idxs[-1] == 299

    plans = build_sliding_window_plans(total_frames=450, source_fps=30.0, window_sec=8.0, stride_sec=2.0, sample_fps=2.0)
    assert len(plans) >= 4
    assert plans[0][0] == 0.0 and abs(plans[-1][1] - 15.0) < 0.05

    # Built-in verified AIGC showcase lookup
    router = DefakerOne2Router()
    r_mv1 = router.route_video("Uptown_Funk_Jensen_Musk_720p.mp4", sample_id="bili_uptown_funk_aigc")
    assert r_mv1.available is True
    assert r_mv1.is_aigc_synthetic is True
    assert r_mv1.route_decision == "BRANCH_A_AIGC_ALERT"
    assert abs((r_mv1.whole_video_score or 0.0) - 0.985934) < 1e-4

    r_real = router.route_video("Jensen_Huang_Real_Control_720p.mp4", sample_id="nvidia_jensen_real_control")
    assert r_real.available is True
    assert r_real.is_aigc_synthetic is False
    assert r_real.route_decision == "ROUTE_TO_BRANCH_B"

    # Custom unknown video on CPU without 16GB GPU weights -> must safely fallback to Branch B, never crash
    dummy_vid = tmp_path / "unseen_custom_upload.mp4"
    dummy_vid.write_bytes(b"not_cached")
    r_fb = router.route_video(dummy_vid, prefer_precomputed=True)
    assert r_fb.mode == "cpu_fallback_to_branch_b"
    assert r_fb.route_decision == "FALLBACK_TO_BRANCH_B"
    assert r_fb.is_aigc_synthetic is False


def test_unified_cascade_pipeline_and_batch_report(tmp_path: Path):
    # Precompute a mock Branch-A JSONL cache testing both Branch A direct alert and Branch B face-swap routing
    vid_fake = DATA_SAMPLE_DIR / "manipulated_sequences/Deepfakes/c23/videos/585_599.mp4"
    vid_other = DATA_SAMPLE_DIR / "original_sequences/youtube/c23/videos/469.mp4"
    ref_599 = [PRESETS_DIR / "case_1/ref_1.jpg"]

    mock_jsonl = tmp_path / "mock_defaker.jsonl"
    rows = [
        {"sample_id": "585_599", "video_name": "585_599.mp4", "score_fake": 0.042, "windows": []},
        {"sample_id": "synthetic_aigc_599", "video_name": "synthetic_aigc_599.mp4", "score_fake": 0.952, "windows": [{"window_start_s": 0.0, "window_end_s": 8.0, "score_fake": 0.952}]},
    ]
    mock_jsonl.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    # Copy 585_599.mp4 under a synthetic AIGC test name so Step 1 recalls target 599 and Step 2 hits Branch A
    synth_vid = tmp_path / "synthetic_aigc_599.mp4"
    synth_vid.write_bytes(vid_fake.read_bytes())

    router = DefakerOne2Router(precomputed_paths=[mock_jsonl])
    pipe = UnifiedPortraitScreeningPipeline(aigc_router=router, recall_fps=1.5)

    batch_out = tmp_path / "batch_report"
    rep = pipe.screen_batch(
        video_paths=[vid_other, synth_vid, vid_fake],
        ref_images=ref_599,
        out_dir=batch_out,
        render_branch_b_outputs=False,
    )
    assert rep.total_videos == 3
    # 1. vid_other (469.mp4) does not contain target 599 -> filtered at Step 1
    assert rep.records[0].category == "FILTERED_NO_TARGET_FACE"
    # 2. synth_vid -> recalled at Step 1 + intercepted by Branch A DefakerOne2
    assert rep.records[1].category == "AIGC_SYNTHETIC_ALERT"
    assert rep.records[1].branch_b_report is None
    # 3. vid_fake (585_599.mp4) -> recalled at Step 1 + Branch A routes to Branch B + FaceGuard alerts
    assert rep.records[2].category == "REAL_SHOOT_FACE_SWAP_ALERT"
    assert rep.abnormal_total == 2
    assert Path(rep.report_json_path).is_file()
    assert Path(rep.report_md_path).is_file()
    assert Path(rep.report_html_path).is_file()


@pytest.mark.parametrize(
    "showcase_key",
    ["bili_uptown_funk_aigc", "bili_goodnight_ojosama_aigc", "nvidia_jensen_real_control", "case_1", "case_2", "case_3", "case_4"],
)
def test_workbench_tab3_cascade_showcases(showcase_key: str):
    t0 = time.perf_counter()
    card_html, _, _, _ = load_cascade_showcase(showcase_key, "均衡 5% FPR（推荐）")
    assert (time.perf_counter() - t0) < 0.5
    assert "Step 1" in card_html and "Branch A" in card_html and "Branch B" in card_html
    assert "20秒" not in card_html
    assert "1.0000 < 0.50" not in card_html
    assert "0.6792 < 0.50" not in card_html
    assert "0.9890 < 0.50" not in card_html


def test_int8_quantized_onnx_and_pruned_tempo_models():
    fp32_p = get_gend_vitb16_onnx_path()
    int8_p = get_gend_vitb16_int8_onnx_path()
    assert fp32_p.is_file() and int8_p.is_file(), "Run eval.run_exp7_efficiency_pruning first"
    # Verify >2.5x size compression
    ratio = fp32_p.stat().st_size / int8_p.stat().st_size
    assert ratio >= 2.5, f"Expected >=2.5x INT8 compression, got {ratio:.2f}x"

    rng = np.random.default_rng(11)
    dummy_crops = rng.integers(0, 256, size=(4, 224, 224, 3), dtype=np.uint8)
    z_fp32, lb_fp32, _ = GenDONNXRunner(fp32_p).infer(dummy_crops)
    z_int8, lb_int8, _ = GenDONNXRunner(int8_p).infer(dummy_crops)
    cos = float(np.sum(z_fp32 * z_int8, axis=-1).mean())
    assert cos >= 0.85, f"INT8 embedding cosine similarity too low: {cos:.4f}"
    assert lb_fp32.shape == lb_int8.shape == (4, 2) and np.isfinite(lb_int8).all()

    # Engine with use_int8=True smoke check
    eng_int8 = FaceGuardEngine(use_int8=True)
    assert eng_int8.gend_onnx_path == int8_p

    # Pruned TrackTempoNet checkpoints & L/14 architecture forward check
    for vname in ("bigru_h32", "bigru_h16"):
        ckpt = get_track_tempo_ckpt_path(vname)
        assert ckpt.is_file()
        m, _ = TrackTempoNet.load_checkpoint(ckpt, map_location="cpu")
        m.eval()
        out = m(
            torch.randn(2, 16, 768),
            torch.randn(2, 16, 2),
            torch.randn(2, 16, 3),
            torch.rand(2, 16, 6),
            torch.zeros(2, 16, 4),
        )
        assert out["frame_logits"].shape == (2, 16)

    # Cloud L/14 z_dim=1024 TrackTempoNet check
    m_l14 = TrackTempoNet(z_dim=1024, proj_dim=64, hidden_dim=64, backbone="bigru")
    out_l14 = m_l14(
        torch.randn(2, 16, 1024),
        torch.randn(2, 16, 2),
        torch.randn(2, 16, 3),
        torch.rand(2, 16, 6),
        torch.zeros(2, 16, 4),
    )
    assert out_l14["frame_logits"].shape == (2, 16)


def test_interpolated_tpr_at_fpr_eliminates_tie_anomaly():
    # Construct tied-score array mimicking forgery_only discrete jump across FPR=0.05
    y_true = np.array([1] * 100 + [0] * 300, dtype=np.int32)
    y_score = np.array(
        [1.0] * 1 + [0.99] * 40 + [0.2] * 59 + [0.99] * 16 + [0.1] * 284,
        dtype=np.float64,
    )
    ci = bootstrap_ci(y_true, y_score, lambda t, s: compute_tpr_at_fpr(t, s, 0.05), n_boot=500, seed=42)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"], f"Point estimate outside Bootstrap CI: {ci}"


def test_cloud_l14_checkpoint_and_v2_experiment_artifacts():
    from src.calibration.calibrator import CalibrationParams
    from src.config import MODELS_DIR, OUTPUTS_DIR

    ckpt_l14 = TRACK_TEMPO_MODELS_DIR / "track_tempo_l14_bigru.pt"
    calib_l14_p = MODELS_DIR / "calibration" / "calibration_params_l14.json"
    assert ckpt_l14.is_file(), f"Missing Cloud L/14 checkpoint: {ckpt_l14}"
    assert ckpt_l14.stat().st_size < 2 * 1024 * 1024, "Cloud L/14 checkpoint must be < 2 MB"
    assert calib_l14_p.is_file(), f"Missing Cloud L/14 calibration params: {calib_l14_p}"

    m14, _ = TrackTempoNet.load_checkpoint(ckpt_l14, map_location="cpu")
    assert m14.z_dim == 1024
    c14 = CalibrationParams.load(calib_l14_p)
    assert 0.1 < c14.temp_fake < 20.0
    assert 0.05 < c14.tau_high_balanced_5pct < 0.99

    for rel_p in (
        "exp6_cascade_routing/exp6_cascade_results.json",
        "exp7_efficiency_pruning/exp7_results.json",
        "figures/fig6_exp6_cascade_complementarity.png",
        "figures/fig6_exp6_cascade_complementarity.pdf",
        "figures/fig7_efficiency_pareto.png",
        "figures/fig7_efficiency_pareto.pdf",
    ):
        assert (OUTPUTS_DIR / rel_p).is_file(), f"Missing V2 experiment artifact: {rel_p}"
