#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"

fail_streak=0
while true; do
  set +e
  out="$(timeout -k 5 45s bash scripts/colab_cli.sh exec --timeout 35 -s faceguard_a100 -f data_tools/colab/poll_status.py 2>&1)"
  rc=$?
  set -e
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') (rc=${rc}) ==="
  echo "$out"

  if echo "$out" | grep -q "\[PIPELINE_DONE\]"; then
    echo "Cloud pipeline finished successfully."
    exit 0
  fi
  if echo "$out" | grep -q "\[PIPELINE_FAILED\]"; then
    echo "Cloud pipeline reported failure!" >&2
    exit 1
  fi
  if [[ $rc -ne 0 ]]; then
    fail_streak=$((fail_streak + 1))
    echo "[WARN] Poll failed/timed out (streak=${fail_streak}/4)" >&2
    if [[ $fail_streak -ge 4 ]]; then
      echo "[ERROR] 4 consecutive poll failures." >&2
      exit 2
    fi
  else
    fail_streak=0
  fi
  sleep 60
done
