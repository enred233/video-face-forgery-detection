"""Phase 1 foundation unit tests: weights, YuNet, alignment, 6D quality, ArcFace, tracker, GenD-CLIP, TrackTempoNet, calibration, and zero-leakage splits."""

from __future__ import annotations

import hashlib
import os
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from src.env_config import configure_environment

configure_environment()
from transformers import CLIPVisionConfig, CLIPVisionModel

from data_tools.splits import (
    DFD_NONTEST_ACTORS,
    DFD_TEST_ACTORS,
    DFD_TRAIN_ACTORS,
    DFD_VAL_ACTORS,
    assert_disjoint_sets,
    ensure_ffpp_splits,
    get_ffpp_clip_split_map,
    get_ffpp_source_id_splits,
    parse_celebdf_relpath,
    parse_dfd_filename,
    parse_ffpp_identity,
    validate_celebdf_reference_pair,
    validate_dfd_reference_pair,
)
from src.calibration import (
    CalibrationParams,
    classify_tracklet_decision,
    compute_ece,
    decode_hysteresis_intervals,
    fit_neyman_pearson_threshold,
    fit_temperature_scaling,
)
from src.config import (
    B4_WEIGHTS_PATH,
    DATA_SAMPLE_DIR,
    YUNET_ONNX_PATH,
    get_arcface_onnx_path,
    get_ffmpeg_executable,
)
from src.models import (
    GenDCLIP,
    GenDLoss,
    PairedSymmetricAugmentor,
    TempoLoss,
    TrackTempoNet,
)
from src.perception import (
    ArcFaceEmbedder,
    FaceTracker,
    YuNetDetector,
    align_face_dual,
    compute_identity_signals,
    compute_quality_6d,
    interpolate_track_to_all_frames,
)
from src.schemas import BusinessState, TrackletFeatures


def test_environment_isolation_and_weights():
    assert os.environ.get("HF_HOME", "").startswith("D:")
    assert os.environ.get("TORCH_HOME", "").startswith("D:")
    assert os.environ.get("FACEGUARD_CACHE_DIR", "").startswith("D:")
    assert YUNET_ONNX_PATH.is_file()
    assert B4_WEIGHTS_PATH.is_file(), "Run scripts/fetch_b4_weights.py first"
    b4_sha = hashlib.sha256(B4_WEIGHTS_PATH.read_bytes()).hexdigest()
    assert b4_sha == "74cbd82d7be1bf5e6adec717824274a95b4509b02e1e78401608d32b3cbeaf0f"
    arc_path = get_arcface_onnx_path()
    assert arc_path.is_file(), f"ArcFace ONNX missing at {arc_path}"
    assert get_ffmpeg_executable() is not None


def test_perception_on_ffpp_sample_585():
    vid_real = DATA_SAMPLE_DIR / "original_sequences" / "youtube" / "c23" / "videos" / "585.mp4"
    vid_fake = DATA_SAMPLE_DIR / "manipulated_sequences" / "Deepfakes" / "c23" / "videos" / "585_599.mp4"
    assert vid_real.is_file() and vid_fake.is_file()

    det = YuNetDetector(score_threshold=0.85)
    arc = ArcFaceEmbedder()
    tracker = FaceTracker(fps=30.0)

    cap = cv2.VideoCapture(str(vid_real))
    assert cap.isOpened()
    # Sample frames around frame 322 where both foreground and background profile face appear
    target_frames = [30, 36, 150, 310, 320, 322, 324, 326]
    multi_face_seen = False
    for fidx in target_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        assert ok
        faces = det.detect(frame)
        if len(faces) >= 2:
            multi_face_seen = True
        crops_112 = []
        enriched = []
        fh, fw = frame.shape[:2]
        for face in faces:
            aligned = align_face_dual(frame, face["landmarks_5x2"], return_112=True, return_224=True)
            assert aligned["crop_112_rgb"].shape == (112, 112, 3)
            assert aligned["crop_224_rgb"].shape == (224, 224, 3)
            q = compute_quality_6d(
                bbox_xywh=face["bbox_xywh"],
                frame_wh=(fw, fh),
                det_score=face["det_score"],
                crop_112_rgb=aligned["crop_112_rgb"],
                landmarks_5x2=face["landmarks_5x2"],
                lstsq_residual=aligned["lstsq_residual"],
            )
            assert q.shape == (6,) and np.all(np.isfinite(q))
            crops_112.append(aligned["crop_112_rgb"])
            enriched.append({**face, "quality_6d": q, "crop_224_rgb": aligned["crop_224_rgb"]})
        embs = arc.embed_crops(crops_112)
        assert embs.shape == (len(faces), 512)
        norms = np.linalg.norm(embs, axis=-1)
        assert np.allclose(norms, 1.0, atol=1e-4)
        tracker.step(fidx, fidx / 30.0, enriched, embs)
    cap.release()

    assert multi_face_seen, "Expected at least 2 faces in original 585 around frame 322"
    tracks = tracker.finalize(min_length=2)
    assert len(tracks) >= 2, f"Expected foreground & background tracklets, got {len(tracks)}"

    # Test identity signal computation with & without reference
    e_seq = np.stack(tracks[0].embeddings, axis=0)
    id_no_ref = compute_identity_signals(e_seq, None)
    assert id_no_ref.shape == (len(e_seq), 4)
    assert np.allclose(id_no_ref[:, :3], 0.0)
    id_with_ref = compute_identity_signals(e_seq, e_seq[:2])
    assert np.allclose(id_with_ref[:, 2], 1.0)
    assert float(id_with_ref[:, 0].mean()) > 0.85

    # Test dense frame interpolation
    dense = interpolate_track_to_all_frames(
        np.array(tracks[0].frame_indices),
        np.stack(tracks[0].bboxes),
        np.full(len(tracks[0].frame_indices), 0.25, dtype=np.float32),
        total_frames=359,
        max_gap_frames=15,
    )
    assert 321 in dense and 323 in dense


def test_gend_clip_and_symmetric_augmentation():
    # Lightweight tiny CLIP config for fast CPU unit verification
    cfg = CLIPVisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=224,
        patch_size=16,
    )
    tiny_vision = CLIPVisionModel(cfg)
    model = GenDCLIP(backbone_name="tiny-clip-test", mode="gend", vision_model=tiny_vision)
    stats = model.parameter_stats()
    # Vision LN-only tuning should be tiny fraction of vision params
    assert 0.0 < stats["vision_trainable_pct"] < 5.0

    # Paired symmetric augmentation: identical input images must yield bit-identical outputs
    aug = PairedSymmetricAugmentor(seed=123, enable_degradation=True)
    img_a = np.random.default_rng(7).integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    img_b = img_a.copy()
    for _ in range(10):
        out_a, out_b, _ = aug.augment_pair(img_a, img_b)
        assert out_a.shape == (224, 224, 3)
        assert np.array_equal(out_a, out_b)

    # Forward & loss backward check
    x = torch.randn(4, 3, 224, 224)
    out = model(x)
    assert out["z_cls"].shape == (4, 64)
    assert torch.allclose(out["z_cls"].norm(dim=-1), torch.ones(4), atol=1e-5)
    loss_fn = GenDLoss()
    loss, metrics = loss_fn(
        out["z_cls"],
        out["logits_bin"],
        out["logits_type"],
        y_bin=torch.tensor([0, 1, 0, 1]),
        y_type=torch.tensor([0, 1, 0, 2]),
    )
    loss.backward()
    assert np.isfinite(metrics["loss_total"])
    vision_inner = getattr(model.vision, "vision_model", model.vision)
    assert vision_inner.post_layernorm.weight.grad is not None

    # Check delta save/load roundtrip
    tmp_ckpt = Path("D:/tmp/test_gend_delta.pt")
    model.save_delta_checkpoint(tmp_ckpt, meta={"epoch": 1})
    model2 = GenDCLIP(backbone_name="tiny-clip-test", mode="gend", vision_model=CLIPVisionModel(cfg))
    meta = model2.load_delta_checkpoint(tmp_ckpt)
    assert meta["epoch"] == 1
    tmp_ckpt.unlink(missing_ok=True)


def test_track_tempo_backbones_and_ref_dropout():
    B, T, D = 6, 32, 768
    z_cls = torch.randn(B, T, D)
    logits_bin = torch.randn(B, T, 2)
    logits_type = torch.randn(B, T, 3)
    q_t = torch.rand(B, T, 6)
    id_feats = torch.ones(B, T, 4)
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[0, 24:] = False

    for backbone in ("bigru", "tcn", "transformer"):
        net = TrackTempoNet(z_dim=D, backbone=backbone, ref_dropout_prob=0.5)
        net.train()
        out = net(z_cls, logits_bin, logits_type, q_t, id_feats, mask=mask)
        assert out["frame_logits"].shape == (B, T)
        assert out["id_match_logit"].shape == (B,)
        assert out["type_logits"].shape == (B, 3)

        loss_fn = TempoLoss()
        y_frame = torch.zeros(B, T)
        y_frame[:, 10:20] = 1.0
        y_id = torch.tensor([1, 0, 1, 0, 1, 0], dtype=torch.float32)
        y_type = torch.tensor([1, 0, 2, 0, 1, 0], dtype=torch.long)
        loss, _ = loss_fn(out, y_frame, mask, y_id=y_id, y_type=y_type)
        loss.backward()

        net.eval()
        out_drop = net(z_cls, logits_bin, logits_type, q_t, id_feats, mask=mask, force_ref_drop=True)
        assert torch.allclose(out_drop["effective_has_ref"], torch.zeros(B))


def test_calibration_hysteresis_and_five_states():
    rng = np.random.default_rng(42)
    val_logits = np.concatenate([rng.normal(-2.0, 0.8, 300), rng.normal(2.2, 0.9, 300)])
    val_labels = np.concatenate([np.zeros(300), np.ones(300)])
    ts_res = fit_temperature_scaling(val_logits, val_labels)
    assert ts_res["temperature"] > 0.0
    assert compute_ece(1 / (1 + np.exp(-val_logits / ts_res["temperature"])), val_labels) <= 0.10

    neg_probs = 1.0 / (1.0 + np.exp(-val_logits[:300] / ts_res["temperature"]))
    tau_1 = fit_neyman_pearson_threshold(neg_probs, 0.01)
    tau_5 = fit_neyman_pearson_threshold(neg_probs, 0.05)
    assert tau_1 >= tau_5

    # Hysteresis interval decoding on a 10s (100-frame @ 10fps) spliced track
    ts = np.arange(100, dtype=np.float32) * 0.1
    fi = np.arange(100, dtype=np.int32) * 3
    probs = np.full(100, 0.08, dtype=np.float32)
    probs[30:65] = 0.88
    probs[45] = 0.45  # dip stays above tau_low (~0.35), so segment shouldn't split
    ivs = decode_hysteresis_intervals(ts, fi, probs, tau_high=0.60, tau_low=0.39)
    assert len(ivs) == 1
    assert abs(ivs[0].t_start - 3.0) < 0.2 and abs(ivs[0].t_end - 6.4) < 0.2

    # 5-state business matrix verification
    calib = CalibrationParams(tau_high_balanced_5pct=0.50, tau_id_match=0.50)
    base_trk = TrackletFeatures(
        track_id=1,
        video_id="demo",
        fps=30.0,
        total_video_frames=300,
        frame_indices=fi,
        timestamps_sec=ts,
        bboxes_xywh=np.tile([100, 100, 120, 120], (100, 1)).astype(np.float32),
        min_sides_px=np.full(100, 120.0, dtype=np.float32),
        q_t=np.ones((100, 6), dtype=np.float32),
        z_cls=np.zeros((100, 768), dtype=np.float32),
        logits_bin=np.zeros((100, 2), dtype=np.float32),
        logits_type=np.zeros((100, 3), dtype=np.float32),
        id_jitter=np.zeros(100, dtype=np.float32),
    )
    q_gate = np.ones(100, dtype=np.float32)

    d_target_real = classify_tracklet_decision(
        base_trk, np.full(100, -3.0), 2.0, np.array([2.0, -1.0, -1.0]), q_gate, 0.8, 0.85, True, calib
    )
    assert d_target_real.state == BusinessState.TARGET_REAL

    d_target_fake = classify_tracklet_decision(
        base_trk, np.full(100, 3.0), 1.0, np.array([-2.0, 2.5, 0.1]), q_gate, 0.42, 0.48, True, calib
    )
    assert d_target_fake.state == BusinessState.TARGET_FORGERY_ALERT
    assert d_target_fake.forgery_subtype == "IDENTITY_SWAP"

    d_unrel_real = classify_tracklet_decision(
        base_trk, np.full(100, -3.0), -2.0, np.array([2.0, -1.0, -1.0]), q_gate, 0.1, 0.15, True, calib
    )
    assert d_unrel_real.state == BusinessState.UNRELATED_REAL

    d_non_target_fake = classify_tracklet_decision(
        base_trk, np.full(100, 3.0), -2.0, np.array([-2.0, 2.5, 0.1]), q_gate, 0.1, 0.15, True, calib
    )
    assert d_non_target_fake.state == BusinessState.NON_TARGET_FORGERY

    # Low-quality < 48px -> Abstain
    low_trk = TrackletFeatures(**{**base_trk.__dict__, "min_sides_px": np.full(100, 32.0, dtype=np.float32)})
    d_abstain = classify_tracklet_decision(
        low_trk, np.full(100, -2.0), 2.0, np.array([2.0, -1.0, -1.0]), q_gate, 0.8, 0.85, True, calib
    )
    assert d_abstain.state == BusinessState.LOW_QUALITY_SKIP


def test_zero_leakage_splits_and_identity_rules():
    ensure_ffpp_splits()
    id_splits = get_ffpp_source_id_splits()
    assert len(id_splits["train"]) == 720
    assert len(id_splits["val"]) == 140
    assert len(id_splits["test"]) == 140
    clip_map = get_ffpp_clip_split_map()
    assert len(clip_map) > 0

    # FF++ identity mapping: swap A_B -> target B; reenactment A_B -> target A
    assert parse_ffpp_identity("Deepfakes", "585_599")["target_portrait_actor"] == "599"
    assert parse_ffpp_identity("FaceShifter", "599_585")["target_portrait_actor"] == "585"
    assert parse_ffpp_identity("Face2Face", "585_599")["target_portrait_actor"] == "585"
    assert parse_ffpp_identity("NeuralTextures", "585_599")["target_portrait_actor"] == "585"

    # DFD actor disjointness
    assert_disjoint_sets(set(DFD_TRAIN_ACTORS), set(DFD_VAL_ACTORS), set(DFD_TEST_ACTORS), name="DFD")
    assert_disjoint_sets(set(DFD_NONTEST_ACTORS), set(DFD_TEST_ACTORS), name="DFD_nontest_vs_test")
    assert parse_dfd_filename("19_20__kitchen_still__ABCD")["split"] == "test"
    assert parse_dfd_filename("01_20__kitchen_still__ABCD")["split"] == "mixed_drop"
    with pytest.raises(ValueError):
        validate_dfd_reference_pair("19_20__kitchen_still__ABCD", "20__kitchen_still")
    validate_dfd_reference_pair("19_20__kitchen_still__ABCD", "20__outside_talking_pan_laughing")

    # Celeb-DF-v2 parsing & cross-interview enforcement
    c_info = parse_celebdf_relpath("Celeb-synthesis/id1_id3_0002.mp4")
    assert c_info["target_portrait_actor"] == "id3"
    with pytest.raises(ValueError):
        validate_celebdf_reference_pair("Celeb-synthesis/id1_id3_0002.mp4", "Celeb-real/id1_0002.mp4")
    validate_celebdf_reference_pair("Celeb-synthesis/id1_id3_0002.mp4", "Celeb-real/id3_0005.mp4")
