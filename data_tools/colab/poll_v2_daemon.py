"""Short-lived (<1s) poller for detached Colab V2 GPU daemon: streams new log lines and prints sentinel status."""

from __future__ import annotations

import json
from pathlib import Path

log_path = Path("/content/v2_daemon.log")
status_path = Path("/content/v2_daemon_status.json")
offset_path = Path("/content/v2_daemon_offset.txt")

offset = int(offset_path.read_text(encoding="utf-8").strip()) if offset_path.is_file() else 0
if log_path.is_file():
    raw = log_path.read_bytes()
    if len(raw) > offset:
        chunk = raw[offset:].decode("utf-8", errors="replace")
        # Keep individual poll output bounded (<24 KB) while never losing tail progress
        if len(chunk) > 24000:
            chunk = "...[middle log lines omitted]...\n" + chunk[-24000:]
        print(chunk, end="" if chunk.endswith("\n") else "\n", flush=True)
        offset_path.write_text(str(len(raw)), encoding="utf-8")

st = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {"status": "starting"}
print(f"__V2_DAEMON_STATUS__={json.dumps(st)}", flush=True)
