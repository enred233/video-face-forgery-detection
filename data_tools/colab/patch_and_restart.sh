#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"

echo "=== Install onnxscript & check GPU/CPU/Disk ==="
bash scripts/colab_cli.sh install -s faceguard_a100 onnxscript
bash scripts/colab_cli.sh upload -s faceguard_a100 src/models/gend_clip.py /content/faceguard/src/models/gend_clip.py
bash scripts/colab_cli.sh usage
echo 'import os, subprocess; print(subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).decode()); print("nproc:", os.cpu_count()); print(subprocess.check_output(["df", "-h", "/content"]).decode())' | bash scripts/colab_cli.sh exec --timeout 30 -s faceguard_a100

echo "=== Restart detached cloud_pipeline.py with patched gend_clip.py ==="
echo 'import os, signal, time; from pathlib import Path
p = Path("/content/work/pipeline.pid")
if p.is_file():
    pid = int(p.read_text().strip())
    try:
        os.kill(pid, signal.SIGTERM)
        time.sleep(1.0)
    except ProcessLookupError:
        pass
    p.unlink(missing_ok=True)
' | bash scripts/colab_cli.sh exec --timeout 30 -s faceguard_a100
bash scripts/colab_cli.sh exec --timeout 60 -s faceguard_a100 -f data_tools/colab/launch_pipeline.py
