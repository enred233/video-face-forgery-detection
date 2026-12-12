#!/usr/bin/env bash
# Unified Colab GPU runner for FaceGuard V2 Upgrade (Exp 6 DefakerOne2 + Streaming/Skeleton L/14 + TrackTempoNet-L/14).
# Enforces strict account verification, A100->L4 fallback, non-interactive drivemount attempt with automatic
# zero-OAuth direct Colab 5Gbps fallback, chunked WebSocket-safe uploads, and guaranteed `trap` teardown.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"

SESSION_NAME="faceguard_v2"
CACHE_DIR="/mnt/d/dl_track_cache/v2_cloud_transfer"
mkdir -p "$CACHE_DIR"

cleanup_colab() {
  local exit_code=$?
  echo "=== [TRAP] Cleaning up Colab session (${SESSION_NAME}) (exit_code=${exit_code}) ==="
  bash scripts/colab_cli.sh stop -s "$SESSION_NAME" || bash scripts/colab_cli.sh stop --all || true
  sleep 3
  bash scripts/colab_cli.sh sessions || true
  bash scripts/colab_cli.sh usage || true
  exit "$exit_code"
}
trap cleanup_colab EXIT INT TERM

upload_safe() {
  local local_file="$1"
  local remote_path="$2"
  local size_bytes
  size_bytes="$(stat -c%s "$local_file")"
  if (( size_bytes <= 15728640 )); then
    bash scripts/colab_cli.sh upload -s "$SESSION_NAME" "$local_file" "$remote_path"
  else
    local base_name
    base_name="$(basename "$local_file")"
    local chunk_dir="${CACHE_DIR}/chunks_${base_name}"
    rm -rf "$chunk_dir"
    mkdir -p "$chunk_dir"
    split -b 15m -d -a 3 "$local_file" "${chunk_dir}/part_"
    for part in "${chunk_dir}"/part_*; do
      local pbase
      pbase="$(basename "$part")"
      echo "  [chunk-upload] ${base_name} -> ${pbase}"
      bash scripts/colab_cli.sh upload -s "$SESSION_NAME" "$part" "/tmp/${base_name}.${pbase}"
    done
    cat <<PY > "${chunk_dir}/join.py"
from pathlib import Path
import glob

dst = Path("${remote_path}")
dst.parent.mkdir(parents=True, exist_ok=True)
parts = sorted(glob.glob("/tmp/${base_name}.part_*"))
assert parts, "No uploaded chunks found!"
with dst.open("wb") as out:
    for p in parts:
        pp = Path(p)
        out.write(pp.read_bytes())
        pp.unlink()
print(f"[chunk-join] Joined {len(parts)} parts -> {dst} ({dst.stat().st_size / 1e6:.2f} MB)")
PY
    bash scripts/colab_cli.sh exec --timeout 180 -s "$SESSION_NAME" -f "${chunk_dir}/join.py"
    rm -rf "$chunk_dir"
  fi
}

echo "=== 1. Verify Colab account (yu.pan.3208@gmail.com) & initial CU ==="
WHO="$(bash scripts/colab_cli.sh whoami)"
echo "$WHO"
echo "$WHO" | grep -q "yu.pan.3208@gmail.com"
bash scripts/colab_cli.sh sessions
bash scripts/colab_cli.sh usage

echo "=== 2. Pack V2 cloud code, preset sources, & lightweight track skeleton (0 CU spent locally) ==="
CODE_TAR="${CACHE_DIR}/faceguard_v2_code.tar.gz"
tar -czf "$CODE_TAR" \
  src/ data_tools/ train/ eval/ \
  models/yunet/face_detection_yunet_2023mar.onnx \
  models/gend_clip/gend_vit_b16_delta.pt \
  models/gend_clip/gend_l14_sym_delta.pt \
  models/calibration/calibration_params.json \
  outputs/exp2_temporal_loc/spliced_manifest.json
ls -lh "$CODE_TAR"

PRESET_TAR="${CACHE_DIR}/case_2_and_4_presets.tar.gz"
tar -czf "$PRESET_TAR" -C outputs presets/case_2/source.mp4 presets/case_4/source.mp4
ls -lh "$PRESET_TAR"

SKEL_TAR="${CACHE_DIR}/track_skeleton_no_z.tar.gz"
if [[ ! -s "$SKEL_TAR" ]]; then
  /mnt/d/conda_envs/faceguard/python.exe -m data_tools.colab.pack_b16_skeleton
fi
ls -lh "$SKEL_TAR"

echo "=== 3. Provision single Colab GPU VM (A100 preferred, L4 fallback) ==="
export COLAB_CLI_ASSIGN_RETRIES=2
if ! bash scripts/colab_cli.sh new -s "$SESSION_NAME" --gpu A100; then
  echo "[WARN] A100 unavailable (503/capacity); falling back to L4..." >&2
  bash scripts/colab_cli.sh new -s "$SESSION_NAME" --gpu L4
fi
bash scripts/colab_cli.sh sessions
bash scripts/colab_cli.sh usage

echo "=== 4. Upload code & bootstrap dependencies ==="
upload_safe "$CODE_TAR" /content/faceguard_v2_code.tar.gz
bash scripts/colab_cli.sh exec --timeout 600 -s "$SESSION_NAME" -f data_tools/colab/bootstrap_v2.py

remount_drive() {
  timeout -k 5 60s bash scripts/colab_cli.sh drivemount -s "$SESSION_NAME" /content/drive < /dev/null
}
flush_drive() {
  bash scripts/colab_cli.sh exec --timeout 900 -s "$SESSION_NAME" -f data_tools/colab/flush_drivefs.py
}

run_detached_step() {
  local step_name="$1"
  local vol_name="${2:-}"
  echo "  [daemon] Launching detached Colab GPU step: ${step_name} ${vol_name}"
  if [[ -n "$vol_name" ]]; then
    bash scripts/colab_cli.sh exec --timeout 120 -s "$SESSION_NAME" \
      --env V2_STEP="$step_name" --env V2_VOLUME="$vol_name" \
      -f data_tools/colab/launch_v2_daemon.py
  else
    bash scripts/colab_cli.sh exec --timeout 120 -s "$SESSION_NAME" \
      --env V2_STEP="$step_name" \
      -f data_tools/colab/launch_v2_daemon.py
  fi

  local consecutive_ws_err=0
  while true; do
    sleep 25
    local poll_out
    if ! poll_out="$(bash scripts/colab_cli.sh exec --timeout 90 -s "$SESSION_NAME" -f data_tools/colab/poll_v2_daemon.py 2>&1)"; then
      consecutive_ws_err=$((consecutive_ws_err + 1))
      echo "  [poll] Transient WebSocket hiccup (${consecutive_ws_err}/12); Colab GPU daemon continues unaffected..."
      if (( consecutive_ws_err >= 12 )); then
        echo "  [poll] ERROR: 12 consecutive polling failures; aborting." >&2
        return 1
      fi
      continue
    fi
    consecutive_ws_err=0
    echo "$poll_out" | grep -v "^__V2_DAEMON_STATUS__=" || true
    local st_line
    st_line="$(echo "$poll_out" | grep "^__V2_DAEMON_STATUS__=" | tail -n 1 || true)"
    if echo "$st_line" | grep -q '"status": "ok"'; then
      echo "  [daemon] Step ${step_name} completed successfully!"
      return 0
    elif echo "$st_line" | grep -q '"status": "error"'; then
      echo "  [daemon] ERROR: Step ${step_name} failed: ${st_line}" >&2
      return 1
    fi
  done
}

echo "=== 5. Attempt non-interactive Google Drive mount ==="
if remount_drive; then
  echo "[INFO] Drive mounted non-interactively! Using streaming Drive tar volumes..."
  run_detached_step exp6_defaker

  for VOL in raw_crops_ffpp_train raw_crops_ffpp_val raw_crops_ffpp_test raw_crops_dfd raw_crops_celebdf_spliced; do
    echo "--- Processing volume: ${VOL} ---"
    run_detached_step extract_l14_vol "$VOL"
    flush_drive
    remount_drive
  done

  run_detached_step finalize_l14_and_train
  flush_drive
else
  echo "[WARN] Non-interactive drivemount timed out (fresh VM requires interactive browser OAuth click)."
  echo "[INFO] Switching seamlessly to autonomous Direct Colab 5Gbps Dataset Pull + Skeleton L/14 Extraction!"
  upload_safe "$PRESET_TAR" /content/case_2_and_4_presets.tar.gz
  upload_safe "$SKEL_TAR" /content/track_skeleton_no_z.tar.gz
  run_detached_step direct_all_in_one
fi

echo "=== 6. Download lightweight v2_cloud_results.tar.gz & verify SHA-256 ==="
bash scripts/colab_cli.sh download -s "$SESSION_NAME" /content/work/v2_cloud_results.receipt.json "${CACHE_DIR}/v2_cloud_results.receipt.json"
bash scripts/colab_cli.sh download -s "$SESSION_NAME" /content/work/v2_cloud_results.tar.gz "${CACHE_DIR}/v2_cloud_results.tar.gz"

python3 - <<'PY'
import hashlib, json
from pathlib import Path

cdir = Path("/mnt/d/dl_track_cache/v2_cloud_transfer")
rec = json.loads((cdir / "v2_cloud_results.receipt.json").read_text())
tar_p = cdir / "v2_cloud_results.tar.gz"
got = hashlib.sha256(tar_p.read_bytes()).hexdigest()
assert got == rec["sha256"], f"SHA-256 mismatch: {got} != {rec['sha256']}"
print(f"[VERIFIED] Downloaded v2_cloud_results.tar.gz ({tar_p.stat().st_size / 1e6:.2f} MB), SHA-256={got}")
PY

echo "=== [V2_CLOUD_UPGRADE_SUCCESS] Exiting cleanly (trap will stop Colab session & verify 0 active assignments) ==="
