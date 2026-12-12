"""Launch `train/cloud_v2_upgrade.py` as a detached background daemon on Colab VM
so transient WebSocket resets between client and Colab never interrupt GPU execution.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

step = os.environ.get("V2_STEP", "direct_all_in_one").strip()
vol = os.environ.get("V2_VOLUME", "").strip()

log_path = Path("/content/v2_daemon.log")
status_path = Path("/content/v2_daemon_status.json")
offset_path = Path("/content/v2_daemon_offset.txt")
runner_script = Path("/content/v2_daemon_runner.py")

log_path.unlink(missing_ok=True)
status_path.unlink(missing_ok=True)
offset_path.write_text("0", encoding="utf-8")

cmd = [sys.executable, "-u", "/content/faceguard/train/cloud_v2_upgrade.py", "--step", step]
if vol:
    cmd.extend(["--volume", vol])

runner_code = f"""import json, os, subprocess, time
from pathlib import Path

t0 = time.time()
status_p = Path("/content/v2_daemon_status.json")
status_p.write_text(json.dumps({{"status": "running", "pid": os.getpid(), "start_ts": t0}}))

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["PYTHONPATH"] = "/content/faceguard"
env["FACEGUARD_CACHE_DIR"] = "/content/cache"
env["HF_HOME"] = "/content/cache/hf_cache"
env["TORCH_HOME"] = "/content/cache/torch_cache"
env["PIP_CACHE_DIR"] = "/content/cache/pip_cache"

with open("/content/v2_daemon.log", "w", encoding="utf-8") as lf:
    rc = subprocess.call({cmd!r}, cwd="/content/faceguard", env=env, stdout=lf, stderr=subprocess.STDOUT)

status_p.write_text(json.dumps({{
    "status": "ok" if rc == 0 else "error",
    "returncode": rc,
    "elapsed_s": round(time.time() - t0, 1),
}}))
"""
runner_script.write_text(runner_code, encoding="utf-8")

proc = subprocess.Popen(
    [sys.executable, "-u", str(runner_script)],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
print(json.dumps({"launched": True, "supervisor_pid": proc.pid, "step": step}), flush=True)
