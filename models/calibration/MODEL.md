# Stage-4 Statistical Calibration Parameters

- `calibration_params.json` and `calibration_params_l14.json` store validation-fitted Temperature Scaling ($T_{\text{fake}}, T_{\text{id}}$), alarm thresholds calibrated at the 5% (balanced) or 1% (strict) false-positive-rate quantiles on validation real videos, supervised identity matching threshold $\tau_{\text{id}}$, low-quality abstain rules (`min_side_px < 48`), and dual-threshold `[t_start, t_end]` interval extraction parameters.
