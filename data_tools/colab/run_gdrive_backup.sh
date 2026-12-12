#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"

remount_drive() {
  timeout -k 5 60s bash scripts/colab_cli.sh drivemount -s faceguard_a100 /content/drive < /dev/null
}

flush_drive() {
  bash scripts/colab_cli.sh exec --timeout 1800 -s faceguard_a100 -f data_tools/colab/flush_drivefs.py
}

run_vol() {
  local vol="$1"
  local timeout_sec="${2:-1800}"
  printf '%s' "$vol" > /tmp/fg_backup_vol.txt
  bash scripts/colab_cli.sh upload -s faceguard_a100 /tmp/fg_backup_vol.txt /tmp/backup_vol.txt
  bash scripts/colab_cli.sh exec --timeout "$timeout_sec" -s faceguard_a100 -f data_tools/colab/backup_volume_drivefs.py
}

echo "=== Step A: Remount Drive & Prep SSD ==="
remount_drive
bash scripts/colab_cli.sh exec --timeout 120 -s faceguard_a100 -f data_tools/colab/prep_drive_backup.py

echo "=== Step B: Stream outputs, track_cache, spliced -> Flush ==="
run_vol "outputs_and_models" 600
run_vol "track_cache_npz" 900
run_vol "spliced_videos" 600
flush_drive
remount_drive

echo "=== Step C: Stream raw_crops_ffpp_train -> Flush ==="
run_vol "raw_crops_ffpp_train" 2400
flush_drive
remount_drive

echo "=== Step D: Stream raw_crops_ffpp_val -> Flush ==="
run_vol "raw_crops_ffpp_val" 2400
flush_drive
remount_drive

echo "=== Step E: Stream raw_crops_ffpp_test -> Flush ==="
run_vol "raw_crops_ffpp_test" 2400
flush_drive
remount_drive

echo "=== Step F: Stream raw_crops_dfd -> Flush ==="
run_vol "raw_crops_dfd" 2400
flush_drive
remount_drive

echo "=== Step G: Stream raw_crops_celebdf_spliced -> Verify -> Final Flush -> Remount & Check ==="
run_vol "raw_crops_celebdf_spliced" 2400
bash scripts/colab_cli.sh exec --timeout 300 -s faceguard_a100 -f data_tools/colab/verify_drivefs_backup.py
flush_drive
remount_drive
bash scripts/colab_cli.sh exec --timeout 120 -s faceguard_a100 -f data_tools/colab/verify_drivefs_backup.py
bash scripts/colab_cli.sh download -s faceguard_a100 /content/work/drive_backup_manifest.json /mnt/d/dl_track_cache/gdrive_backup_manifest.json
rm -f /tmp/fg_backup_vol.txt

echo "[DRIVE_BACKUP_DONE]"
