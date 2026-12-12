#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"

echo "=== 1. Upload patched cloud_extract.py & cloud_train_gend.py ==="
bash scripts/colab_cli.sh upload -s faceguard_a100 train/cloud_extract.py /content/faceguard/train/cloud_extract.py
bash scripts/colab_cli.sh upload -s faceguard_a100 train/cloud_train_gend.py /content/faceguard/train/cloud_train_gend.py

echo "=== 2. Kill old cloud_pipeline process group & clean partial *.tmp.npz ==="
echo 'import os, signal, subprocess, time
from pathlib import Path

pid_p = Path("/content/work/pipeline.pid")
if pid_p.is_file():
    try:
        pid = int(pid_p.read_text().strip())
        pgid = os.getpgid(pid)
        os.killpg(pgid, signal.SIGTERM)
        time.sleep(2.0)
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    except Exception as e:
        print("killpg note:", e)
    pid_p.unlink(missing_ok=True)

subprocess.run(["pkill", "-9", "-f", "cloud_pipeline.py"], check=False)
subprocess.run(["pkill", "-9", "-f", "multiprocessing.spawn"], check=False)
time.sleep(1.0)
for tmp in Path("/content/work/raw_crops").rglob("*.tmp.npz"):
    tmp.unlink(missing_ok=True)
print("Remaining python procs:")
print(subprocess.check_output(["bash", "-c", "ps -eo pid,pcpu,comm --sort=-pcpu | head -n 10"]).decode())
' | bash scripts/colab_cli.sh exec --timeout 30 -s faceguard_a100

echo "=== 3. Relaunch cloud_pipeline.py cleanly ==="
bash scripts/colab_cli.sh exec --timeout 60 -s faceguard_a100 -f data_tools/colab/launch_pipeline.py
