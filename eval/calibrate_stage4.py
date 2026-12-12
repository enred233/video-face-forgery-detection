"""Stage 4 statistical calibration: Temperature scaling, validation FPR quantile thresholds & tau_id."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.calibration.calibrator import (
    CalibrationParams,
    compute_reliability_bins,
    fit_neyman_pearson_threshold,
    fit_temperature_scaling,
    sigmoid_np,
)
from src.config import CACHE_ROOT, CALIBRATION_PARAMS_PATH, OUTPUTS_DIR, TRACK_TEMPO_MODELS_DIR
from src.models.track_tempo import TrackTempoNet
from src.perception.arcface import compute_identity_signals
from train.train_track_tempo import _load_track_from_npz, build_local_track_index


@torch.inference_mode()
def fit_temporal_variant_calibration(
    model: TrackTempoNet,
    npz_root: Path,
    index_data: dict[str, Any] | None = None,
    hysteresis_low_ratio: float = 0.65,
) -> dict[str, float]:
    """Independently fit validation-set Temperature Scaling and 1%/5% FPR quantile thresholds for any TrackTempoNet variant."""
    if index_data is None:
        index_data = build_local_track_index(npz_root)
    model.eval()

    frame_logits_all, frame_labels_all, neg_track_probs = [], [], []
    for it in index_data["spliced_val_items"]:
        trk = _load_track_from_npz(it["npz_path"], it["tid"])
        meta = it["spliced_meta"]
        ts = trk["timestamps"]
        y_f = ((ts >= meta.get("t_start", 0.0)) & (ts <= meta.get("t_end", 0.0))).astype(np.float32)
        T = len(ts)
        id_f = np.zeros((1, T, 4), dtype=np.float32)
        id_f[0, :, 3] = trk["id_jitter"]
        out = model(
            torch.from_numpy(trk["z_cls"][None, ...]),
            torch.from_numpy(trk["logits_bin"][None, ...]),
            torch.from_numpy(trk["logits_type"][None, ...]),
            torch.from_numpy(trk["q_t"][None, ...]),
            torch.from_numpy(id_f),
        )
        frame_logits_all.append(out["frame_logits"][0].numpy())
        frame_labels_all.append(y_f)

    idx_records = json.loads((npz_root / "track_index.json").read_text(encoding="utf-8"))
    for r in idx_records:
        if r["dataset"] == "ffpp" and r["split"] == "val":
            npz_p = npz_root / r["track_npz"]
            if not npz_p.is_file():
                continue
            with np.load(npz_p, allow_pickle=False) as d:
                tids = [int(x) for x in d["track_ids"]]
            for tid in tids:
                trk = _load_track_from_npz(npz_p, tid)
                is_fg = float(trk["is_fg"].mean()) >= 0.5
                y_val = 1.0 if (r["method"] != "original" and is_fg) else 0.0
                T = len(trk["z_cls"])
                id_f = np.zeros((1, T, 4), dtype=np.float32)
                id_f[0, :, 3] = trk["id_jitter"]
                out = model(
                    torch.from_numpy(trk["z_cls"][None, ...]),
                    torch.from_numpy(trk["logits_bin"][None, ...]),
                    torch.from_numpy(trk["logits_type"][None, ...]),
                    torch.from_numpy(trk["q_t"][None, ...]),
                    torch.from_numpy(id_f),
                )
                fl = out["frame_logits"][0].numpy()
                frame_logits_all.append(fl)
                frame_labels_all.append(np.full((T,), y_val, dtype=np.float32))
                if y_val == 0.0:
                    neg_track_probs.append(fl)

    val_actors = sorted(index_data["dfd_val_refs"].keys())
    for it in index_data["dfd_val_items"]:
        trk = _load_track_from_npz(it["npz_path"], it["tid"])
        ta = it["target_actor"]
        if ta not in index_data["dfd_val_refs"] or len(val_actors) < 2:
            continue
        e_seq = trk.get("e_t", np.repeat(trk["e_mean"][None, :], len(trk["z_cls"]), axis=0))
        y_val = 1.0 if it["is_fake"] else 0.0
        same_cands = [r for r in index_data["dfd_val_refs"][ta] if r["scene"] != it["scene"]]
        if same_cands:
            ref_trk = _load_track_from_npz(same_cands[0]["npz_path"], same_cands[0]["tid"])
            id_f = compute_identity_signals(e_seq, ref_trk["e_mean"][None, :])
            out = model(
                torch.from_numpy(trk["z_cls"][None, ...]),
                torch.from_numpy(trk["logits_bin"][None, ...]),
                torch.from_numpy(trk["logits_type"][None, ...]),
                torch.from_numpy(trk["q_t"][None, ...]),
                torch.from_numpy(id_f[None, ...]),
            )
            fl = out["frame_logits"][0].numpy()
            frame_logits_all.append(fl)
            frame_labels_all.append(np.full((len(trk["z_cls"]),), y_val, dtype=np.float32))
            if y_val == 0.0:
                neg_track_probs.append(fl)

    z_fake = np.concatenate(frame_logits_all)
    y_fake = np.concatenate(frame_labels_all)
    ts_fake = fit_temperature_scaling(z_fake, y_fake)
    temp_fake = float(ts_fake["temperature"])

    neg_track_scores = []
    for neg_fl in neg_track_probs:
        p = sigmoid_np(neg_fl / max(temp_fake, 1e-4))
        k = max(1, int(np.ceil(0.20 * len(p))))
        neg_track_scores.append(float(np.sort(p)[-k:].mean()))
    neg_arr = np.asarray(neg_track_scores, dtype=np.float64)
    tau_1pct = round(float(fit_neyman_pearson_threshold(neg_arr, 0.01)), 4)
    tau_5pct = round(float(fit_neyman_pearson_threshold(neg_arr, 0.05)), 4)
    return {
        "temp_fake": round(temp_fake, 5),
        "tau_high_1pct": tau_1pct,
        "tau_high_5pct": tau_5pct,
        "tau_low_5pct": round(tau_5pct * hysteresis_low_ratio, 4),
    }


@torch.inference_mode()
def calibrate_from_validation(
    ckpt_path: Path,
    npz_root: Path,
    out_params_path: Path,
    out_report_dir: Path,
) -> CalibrationParams:
    index_data = build_local_track_index(npz_root)
    model, _ = TrackTempoNet.load_checkpoint(ckpt_path, map_location="cpu")
    model.eval()

    # 1. Collect frame-level logits on FF++ spliced val + DFD val actors
    frame_logits_all, frame_labels_all = [], []
    neg_track_probs = []

    for it in index_data["spliced_val_items"]:
        trk = _load_track_from_npz(it["npz_path"], it["tid"])
        meta = it["spliced_meta"]
        ts = trk["timestamps"]
        y_f = ((ts >= meta.get("t_start", 0.0)) & (ts <= meta.get("t_end", 0.0))).astype(np.float32)
        T = len(ts)
        id_f = np.zeros((1, T, 4), dtype=np.float32)
        id_f[0, :, 3] = trk["id_jitter"]
        out = model(
            torch.from_numpy(trk["z_cls"][None, ...]),
            torch.from_numpy(trk["logits_bin"][None, ...]),
            torch.from_numpy(trk["logits_type"][None, ...]),
            torch.from_numpy(trk["q_t"][None, ...]),
            torch.from_numpy(id_f),
        )
        fl = out["frame_logits"][0].numpy()
        frame_logits_all.append(fl)
        frame_labels_all.append(y_f)

    # Also include FF++ val pure real/fake + DFD val (15..18) for calibration & negative FPR control
    idx_records = json.loads((npz_root / "track_index.json").read_text(encoding="utf-8"))
    for r in idx_records:
        if r["dataset"] == "ffpp" and r["split"] == "val":
            npz_p = npz_root / r["track_npz"]
            if not npz_p.is_file():
                continue
            with np.load(npz_p, allow_pickle=False) as d:
                tids = [int(x) for x in d["track_ids"]]
            for tid in tids:
                trk = _load_track_from_npz(npz_p, tid)
                is_fg = float(trk["is_fg"].mean()) >= 0.5
                y_val = 1.0 if (r["method"] != "original" and is_fg) else 0.0
                T = len(trk["z_cls"])
                id_f = np.zeros((1, T, 4), dtype=np.float32)
                id_f[0, :, 3] = trk["id_jitter"]
                out = model(
                    torch.from_numpy(trk["z_cls"][None, ...]),
                    torch.from_numpy(trk["logits_bin"][None, ...]),
                    torch.from_numpy(trk["logits_type"][None, ...]),
                    torch.from_numpy(trk["q_t"][None, ...]),
                    torch.from_numpy(id_f),
                )
                fl = out["frame_logits"][0].numpy()
                frame_logits_all.append(fl)
                frame_labels_all.append(np.full((T,), y_val, dtype=np.float32))
                if y_val == 0.0:
                    neg_track_probs.append(fl)

    # 2. Collect identity logits on DFD val actors (15..18) cross-scene pairs
    id_logits_all, id_labels_all = [], []
    val_actors = sorted(index_data["dfd_val_refs"].keys())
    for idx, it in enumerate(index_data["dfd_val_items"]):
        trk = _load_track_from_npz(it["npz_path"], it["tid"])
        ta = it["target_actor"]
        if ta not in index_data["dfd_val_refs"] or len(val_actors) < 2:
            continue
        e_seq = trk.get("e_t", np.repeat(trk["e_mean"][None, :], len(trk["z_cls"]), axis=0))
        y_val = 1.0 if it["is_fake"] else 0.0

        # Same-actor different scene
        same_cands = [r for r in index_data["dfd_val_refs"][ta] if r["scene"] != it["scene"]]
        if same_cands:
            ref_trk = _load_track_from_npz(same_cands[0]["npz_path"], same_cands[0]["tid"])
            id_f = compute_identity_signals(e_seq, ref_trk["e_mean"][None, :])
            out = model(
                torch.from_numpy(trk["z_cls"][None, ...]),
                torch.from_numpy(trk["logits_bin"][None, ...]),
                torch.from_numpy(trk["logits_type"][None, ...]),
                torch.from_numpy(trk["q_t"][None, ...]),
                torch.from_numpy(id_f[None, ...]),
            )
            id_logits_all.append(float(out["id_match_logit"][0].item()))
            id_labels_all.append(1.0)
            frame_logits_all.append(out["frame_logits"][0].numpy())
            frame_labels_all.append(np.full((len(trk["z_cls"]),), y_val, dtype=np.float32))
            if y_val == 0.0:
                neg_track_probs.append(out["frame_logits"][0].numpy())

        # Different actor
        other_a = [a for a in val_actors if a != ta][idx % (len(val_actors) - 1)]
        other_cands = index_data["dfd_val_refs"][other_a]
        if other_cands:
            ref_trk = _load_track_from_npz(other_cands[0]["npz_path"], other_cands[0]["tid"])
            id_f = compute_identity_signals(e_seq, ref_trk["e_mean"][None, :])
            out = model(
                torch.from_numpy(trk["z_cls"][None, ...]),
                torch.from_numpy(trk["logits_bin"][None, ...]),
                torch.from_numpy(trk["logits_type"][None, ...]),
                torch.from_numpy(trk["q_t"][None, ...]),
                torch.from_numpy(id_f[None, ...]),
            )
            id_logits_all.append(float(out["id_match_logit"][0].item()))
            id_labels_all.append(0.0)

    z_fake = np.concatenate(frame_logits_all)
    y_fake = np.concatenate(frame_labels_all)
    ts_fake = fit_temperature_scaling(z_fake, y_fake)
    temp_fake = ts_fake["temperature"]

    # Track-level top-20% calibrated probabilities on negative tracks for validation FPR quantile threshold
    neg_track_scores = []
    for neg_fl in neg_track_probs:
        p = sigmoid_np(neg_fl / max(temp_fake, 1e-4))
        k = max(1, int(np.ceil(0.20 * len(p))))
        neg_track_scores.append(float(np.sort(p)[-k:].mean()))
    neg_arr = np.asarray(neg_track_scores, dtype=np.float64)
    tau_1pct = fit_neyman_pearson_threshold(neg_arr, 0.01)
    tau_5pct = fit_neyman_pearson_threshold(neg_arr, 0.05)

    # Identity calibration + balanced F1 threshold search
    z_id = np.asarray(id_logits_all, dtype=np.float64)
    y_id = np.asarray(id_labels_all, dtype=np.float64)
    ts_id = fit_temperature_scaling(z_id, y_id)
    temp_id = ts_id["temperature"]
    p_id_cal = sigmoid_np(z_id / max(temp_id, 1e-4))

    best_tau_id = 0.50
    best_acc = -1.0
    for cand in np.linspace(0.25, 0.75, 51):
        acc = float(((p_id_cal >= cand) == (y_id > 0.5)).mean()) if len(y_id) else 0.5
        if acc > best_acc:
            best_acc = acc
            best_tau_id = float(cand)

    p_fake_before = sigmoid_np(z_fake)
    p_fake_after = sigmoid_np(z_fake / max(temp_fake, 1e-4))
    cal_report = {
        "fake_temperature_scaling": ts_fake,
        "id_temperature_scaling": ts_id,
        "tau_high_strict_1pct": round(tau_1pct, 4),
        "tau_high_balanced_5pct": round(tau_5pct, 4),
        "tau_id_match": round(best_tau_id, 4),
        "val_id_accuracy": round(best_acc, 4),
        "reliability_before": compute_reliability_bins(p_fake_before, y_fake, n_bins=15),
        "reliability_after": compute_reliability_bins(p_fake_after, y_fake, n_bins=15),
        "n_val_frames": int(len(y_fake)),
        "n_val_neg_tracks": int(len(neg_arr)),
        "n_val_id_pairs": int(len(y_id)),
    }

    out_report_dir.mkdir(parents=True, exist_ok=True)
    (out_report_dir / "calibration_report.json").write_text(
        json.dumps(cal_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    params = CalibrationParams(
        temp_fake=temp_fake,
        temp_id=temp_id,
        tau_high_strict_1pct=round(tau_1pct, 4),
        tau_high_balanced_5pct=round(tau_5pct, 4),
        hysteresis_low_ratio=0.65,
        tau_id_match=round(best_tau_id, 4),
        min_side_px=48.0,
        tau_quality_gate=0.25,
        abstain_track_ratio=0.70,
        min_duration_sec=0.50,
        merge_gap_sec=0.30,
        metrics_summary={"fake": ts_fake, "id": ts_id},
    )
    params.save(out_params_path)
    print(f"[calibrate] Saved {out_params_path} -> T_fake={temp_fake}, tau_1%={tau_1pct:.4f}, tau_5%={tau_5pct:.4f}, tau_id={best_tau_id:.4f}", flush=True)
    return params


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=TRACK_TEMPO_MODELS_DIR / "track_tempo_bigru_full.pt")
    p.add_argument("--npz-root", type=Path, default=CACHE_ROOT / "npz")
    p.add_argument("--out-params", type=Path, default=CALIBRATION_PARAMS_PATH)
    p.add_argument("--out-report", type=Path, default=OUTPUTS_DIR / "exp4_calibration_robustness")
    args = p.parse_args()
    calibrate_from_validation(args.ckpt, args.npz_root, args.out_params, args.out_report)


if __name__ == "__main__":
    main()
