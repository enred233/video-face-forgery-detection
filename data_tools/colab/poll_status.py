"""Poll detached cloud_pipeline.py status & tail log on Colab without timing out."""

import json
import os
from pathlib import Path


def main():
    work = Path("/content/work")
    pid_path = work / "pipeline.pid"
    status_path = work / "status.json"
    log_path = work / "pipeline.log"

    alive = False
    pid = None
    if pid_path.is_file():
        try:
            pid = int(pid_path.read_text().strip())
            os.kill(pid, 0)
            alive = True
        except Exception:
            alive = False

    status = {}
    if status_path.is_file():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception as exc:
            status = {"parse_error": str(exc)}

    stage = status.get("stage", "unknown")
    print(f"PID={pid} alive={alive} stage={stage} progress={status.get('progress')} msg={status.get('message')}", flush=True)

    if log_path.is_file():
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        print("--- LOG TAIL (last 20 lines) ---", flush=True)
        for ln in lines[-20:]:
            print(ln, flush=True)

    if stage == "done":
        print("[PIPELINE_DONE]", flush=True)
    elif stage == "failed" or (not alive and stage != "done"):
        print("[PIPELINE_FAILED]", flush=True)
    else:
        print("[PIPELINE_RUNNING]", flush=True)


if __name__ == "__main__":
    main()
