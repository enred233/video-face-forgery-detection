"""Shared ground-truth experiment metric loader for HTML/PDF slides, editable PPTX, and speaking script."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
OUTPUTS_DIR = REPO_ROOT / "outputs"


def _load_json(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_deck_metrics() -> dict[str, Any]:
    """Load all 7 experiment JSON outputs + Cloud L/14 evaluation results into a unified dictionary."""
    exp1 = _load_json(OUTPUTS_DIR / "exp1_static_backbone" / "exp1_bootstrap_summary.json") or {}
    exp2 = _load_json(OUTPUTS_DIR / "exp2_temporal_loc" / "exp2_temporal_results.json") or {"results": []}
    exp3 = _load_json(OUTPUTS_DIR / "exp3_portrait_quadrant" / "exp3_quadrant_results.json") or {"suites": {}}
    exp4 = _load_json(OUTPUTS_DIR / "exp4_calibration_robustness" / "exp4_summary.json") or {}
    exp5 = _load_json(OUTPUTS_DIR / "exp5_ood_error_analysis" / "error_analysis.json") or {"by_category": {}}
    exp6 = _load_json(OUTPUTS_DIR / "exp6_cascade_routing" / "exp6_cascade_results.json") or {}
    exp7 = _load_json(OUTPUTS_DIR / "exp7_efficiency_pruning" / "exp7_results.json") or {}
    l14 = _load_json(OUTPUTS_DIR / "exp2_temporal_loc" / "l14_full_eval_results.json") or {}
    calib_b16 = _load_json(REPO_ROOT / "models" / "calibration" / "calibration_params.json") or {}
    calib_l14 = _load_json(REPO_ROOT / "models" / "calibration" / "calibration_params_l14.json") or {}

    exp2_by_name = {r["method"]: r for r in exp2.get("results", [])}
    raw_row = exp2_by_name.get("GenD-CLIP 单帧 (无平滑)", {})
    ema_row = exp2_by_name.get("GenD-CLIP + EMA 平滑", {})
    bigru_row = exp2_by_name.get("TrackTempoNet-BiGRU (Ours)", {})
    tcn_row = exp2_by_name.get("TrackTempoNet-1D-TCN", {})
    tf_row = exp2_by_name.get("TrackTempoNet-Transformer", {})
    no_qg_row = exp2_by_name.get("BiGRU (w/o 画质门控 q_t)", {})
    no_diff_row = exp2_by_name.get("BiGRU (w/o 帧间差分)", {})
    l14_exp2 = l14.get("exp2_temporal_l14", {})

    # Exp 3 suites
    dfd_s = exp3.get("suites", {}).get("dfd_test10", {}).get("methods", {})
    cel_s = exp3.get("suites", {}).get("celebdf_cross_interview", {}).get("methods", {})

    # Exp 4 split risk-coverage
    rc = exp4.get("risk_coverage", {})
    rc_in = rc.get("in_domain_multiface", rc)
    rc_fs = rc.get("unseen_faceshifter_b16", {})
    l14_rc = l14.get("exp4_aurc_l14", {})

    # Exp 5 error breakdown
    cat5 = exp5.get("by_category", {})
    cat5_l14 = l14.get("exp5_by_category_l14", {})

    # Exp 6 cascade systems
    sys6 = exp6.get("systems", {})
    defaker_s = sys6.get("defaker_only", {})
    fg_b16_s = sys6.get("faceguard_b16_only", {})
    fg_l14_s = sys6.get("faceguard_l14_only", {})
    cas_b16_s = sys6.get("cascade_b16", {})
    cas_l14_s = sys6.get("cascade_l14", {})

    # Exp 7 quantization & pruning
    q_models = exp7.get("static_backbone_quantization", {}).get("models", [])
    q_pt = q_models[0] if len(q_models) > 0 else {}
    q_fp32 = q_models[1] if len(q_models) > 1 else {}
    q_int8 = q_models[2] if len(q_models) > 2 else {}
    p_rows = exp7.get("temporal_network_pruning", [])

    l14_ckpt_p = REPO_ROOT / "models" / "track_tempo" / "track_tempo_l14_bigru.pt"
    l14_size_kb = round(l14_ckpt_p.stat().st_size / 1024.0, 1) if l14_ckpt_p.is_file() else 960.0

    return {
        "l14_model_stats": {
            "params": 242374,
            "size_kb": l14_size_kb,
        },
        "raw": {
            "exp1": exp1,
            "exp2": exp2,
            "exp3": exp3,
            "exp4": exp4,
            "exp5": exp5,
            "exp6": exp6,
            "exp7": exp7,
            "l14": l14,
            "calib_b16": calib_b16,
            "calib_l14": calib_l14,
        },
        "exp2_rows": {
            "single": raw_row,
            "ema": ema_row,
            "bigru": bigru_row,
            "tcn": tcn_row,
            "transformer": tf_row,
            "no_qgate": no_qg_row,
            "no_diff": no_diff_row,
            "l14": l14_exp2,
        },
        "exp3_dfd": dfd_s,
        "exp3_celeb": cel_s,
        "rc_in": rc_in,
        "rc_fs": rc_fs,
        "l14_rc": l14_rc,
        "cat5": cat5,
        "cat5_l14": cat5_l14,
        "sys6": {
            "defaker": defaker_s,
            "fg_b16": fg_b16_s,
            "fg_l14": fg_l14_s,
            "cas_b16": cas_b16_s,
            "cas_l14": cas_l14_s,
        },
        "quant": {
            "pt": q_pt,
            "fp32": q_fp32,
            "int8": q_int8,
        },
        "pruning": p_rows,
    }
