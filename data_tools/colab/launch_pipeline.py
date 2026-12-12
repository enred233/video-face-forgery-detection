"""Launch /content/faceguard/train/cloud_pipeline.py as a detached background process on Colab."""

import os
import subprocess
import sys
from pathlib import Path


def main():
    work = Path("/content/work")
    work.mkdir(parents=True, exist_ok=True)
    log_path = work / "pipeline.log"
    pid_path = work / "pipeline.pid"

    # Kill any prior stray run
    if pid_path.is_file():
        try:
            old_pid = int(pid_path.read_text().strip())
            os.kill(old_pid, 0)
            print(f"Existing pipeline PID {old_pid} already running.", flush=True)
            return
        except Exception:
            pass

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = "/content/faceguard"
    env["FACEGUARD_CACHE_DIR"] = "/content/cache"
    env["HF_HOME"] = "/content/cache/hf_cache"
    env["TORCH_HOME"] = "/content/cache/torch_cache"

    log_f = log_path.open("ab", buffering=0)
    proc = subprocess.Popen(
        [sys.executable, "-u", "/content/faceguard/train/cloud_pipeline.py"],
        cwd="/content/faceguard",
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    pid_path.write_text(str(proc.pid))
    print(f"Launched cloud_pipeline.py with PID={proc.pid}, log={log_path}", flush=True)


if __name__ == "__main__":
    main()
