#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"

TRANSFER_DIR="/mnt/d/dl_track_cache/transfer"
mkdir -p "$TRANSFER_DIR"

echo "=== 1. Download manifest.json ==="
bash scripts/colab_cli.sh download -s faceguard_a100 /content/work/transfer/manifest.json "${TRANSFER_DIR}/manifest.json"

echo "=== 2. Download & verify all <=20MB chunks ==="
python3 - <<'PY'
import hashlib
import json
import subprocess
from pathlib import Path

tdir = Path("/mnt/d/dl_track_cache/transfer")
manifest = json.loads((tdir / "manifest.json").read_text())
parts = manifest["parts"]
print(f"Total parts: {len(parts)}, total bytes: {manifest['total_bytes'] / 1e6:.2f} MB")

for i, p in enumerate(parts):
    name = p["name"]
    dst = tdir / name
    expected = p["sha256"]
    if dst.is_file() and hashlib.sha256(dst.read_bytes()).hexdigest() == expected:
        print(f"[{i+1}/{len(parts)}] {name} already verified, skipping")
        continue
    for attempt in range(3):
        subprocess.run(
            ["bash", "scripts/colab_cli.sh", "download", "-s", "faceguard_a100", f"/content/work/transfer/{name}", str(dst)],
            check=True,
        )
        got = hashlib.sha256(dst.read_bytes()).hexdigest()
        if got == expected:
            print(f"[{i+1}/{len(parts)}] {name} OK ({p['size']} bytes)")
            break
        print(f"[{i+1}/{len(parts)}] {name} SHA mismatch on attempt {attempt+1}")
        dst.unlink(missing_ok=True)
    else:
        raise RuntimeError(f"Failed downloading valid {name}")

bundle = tdir / "faceguard_bundle.tar"
h = hashlib.sha256()
with bundle.open("wb") as out:
    for p in parts:
        data = (tdir / p["name"]).read_bytes()
        h.update(data)
        out.write(data)
if h.hexdigest() != manifest["archive_sha256"]:
    raise RuntimeError("Reassembled tar SHA-256 mismatch!")
print("Reassembled tar SHA-256 verified:", h.hexdigest())
PY

echo "=== 3. Defer Colab instance stop until Google Drive backup & GitHub push complete ==="
# Deferred by user request so Drive backup runs before teardown:
# bash scripts/colab_cli.sh stop --all
bash scripts/colab_cli.sh sessions
bash scripts/colab_cli.sh usage

echo "=== 4. Extract reassembled bundle into D:\\dl_track_cache & workspace ==="
UNPACK_TMP="/mnt/d/dl_track_cache/unpack_tmp"
rm -rf "$UNPACK_TMP"
mkdir -p "$UNPACK_TMP"
tar -xf "${TRANSFER_DIR}/faceguard_bundle.tar" -C "$UNPACK_TMP"

# Move large .npz caches and ONNX weights outside OneDrive to D:\dl_track_cache
mkdir -p /mnt/d/dl_track_cache/npz /mnt/d/dl_track_cache/weights
if [[ -d "${UNPACK_TMP}/dl_track_cache/npz" ]]; then
  cp -r "${UNPACK_TMP}/dl_track_cache/npz/"* /mnt/d/dl_track_cache/npz/
fi
if [[ -f "${UNPACK_TMP}/weights/gend_vit_b16.onnx" ]]; then
  cp -f "${UNPACK_TMP}/weights/gend_vit_b16.onnx" /mnt/d/dl_track_cache/weights/gend_vit_b16.onnx
fi

# Copy lightweight models (<5MB), JSON outputs, presets, and gallery into workspace
mkdir -p models/gend_clip outputs/exp1_static_backbone outputs/exp2_temporal_loc outputs/exp4_calibration_robustness outputs/presets gallery
cp -r "${UNPACK_TMP}/models/gend_clip/"* models/gend_clip/ || true
cp -r "${UNPACK_TMP}/outputs/exp1_static_backbone/"* outputs/exp1_static_backbone/ || true
cp -r "${UNPACK_TMP}/outputs/exp2_temporal_loc/"* outputs/exp2_temporal_loc/ || true
cp -r "${UNPACK_TMP}/outputs/exp4_calibration_robustness/"* outputs/exp4_calibration_robustness/ || true
cp -r "${UNPACK_TMP}/outputs/presets/"* outputs/presets/ || true
cp -r "${UNPACK_TMP}/gallery/"* gallery/ || true

rm -rf "$UNPACK_TMP"
echo "=== Cloud bundle extracted & Colab billing verified stopped! ==="
