#!/usr/bin/env bash
set -euo pipefail

# Ensure we run from repository root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"

echo "=== 1. Verify yupan3208 Colab account & starting CU ==="
bash scripts/colab_cli.sh whoami | grep -q "yu.pan.3208@gmail.com"
bash scripts/colab_cli.sh whoami
bash scripts/colab_cli.sh sessions
bash scripts/colab_cli.sh usage

echo "=== 2. Pack lightweight cloud code archive ==="
mkdir -p /mnt/d/tmp
tar -czf /mnt/d/tmp/faceguard_cloud_code.tar.gz \
  src/ data_tools/ train/ models/yunet/face_detection_yunet_2023mar.onnx
ls -lh /mnt/d/tmp/faceguard_cloud_code.tar.gz

echo "=== 3. Provision single Colab A100 VM ==="
export COLAB_CLI_ASSIGN_RETRIES=2
if ! bash scripts/colab_cli.sh new -s faceguard_a100 --gpu A100; then
  echo "[WARN] A100 assignment failed after retries; falling back to L4..." >&2
  bash scripts/colab_cli.sh new -s faceguard_a100 --gpu L4
fi

echo "=== 4. Upload cloud code & bootstrap VM ==="
bash scripts/colab_cli.sh upload -s faceguard_a100 /mnt/d/tmp/faceguard_cloud_code.tar.gz /content/faceguard_cloud_code.tar.gz
bash scripts/colab_cli.sh exec --timeout 300 -s faceguard_a100 -f data_tools/colab/bootstrap_vm.py
bash scripts/colab_cli.sh exec --timeout 60 -s faceguard_a100 -f data_tools/colab/launch_pipeline.py
echo "=== Provision & launch complete ==="
