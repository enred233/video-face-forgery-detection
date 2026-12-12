"""Prepare visual assets for Slide 11 (Case 1 multi-face frame, Case 2 timeline+heatmap, Case 3 FaceShifter frame, and 3-Tab Unified Workbench UI preview) into external cache `D:/dl_track_cache/slide_assets/`."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request

import cv2

from src.config import CACHE_ROOT, OUTPUTS_DIR, PRESETS_DIR

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
ASSETS_DIR = CACHE_ROOT / "slide_assets"


def _extract_best_annotated_frame(mp4_path: Path, out_png: Path, target_frac: float = 0.50) -> None:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open {mp4_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
    idx = min(max(int(round(total * target_frac)), 0), max(total - 1, 0))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Failed decoding frame {idx} from {mp4_path}")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    ok_enc, buf = cv2.imencode(".png", frame)
    if ok_enc:
        out_png.write_bytes(buf.tobytes())


def _capture_workbench_screenshot(out_png: Path) -> None:
    """Launch app.workbench briefly on an ephemeral port and capture a crisp Chrome Headless screenshot."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"

    py_exe = r"D:\conda_envs\faceguard\python.exe"
    proc = subprocess.Popen(
        [py_exe, "-m", "app.workbench", "--host", "127.0.0.1", "--port", str(port), "--selected-tab", "tab3"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        url = f"http://127.0.0.1:{port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        ready = False
        for _ in range(160):
            if proc.poll() is not None:
                err_txt = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"Workbench exited early ({proc.returncode}): {err_txt}")
            try:
                with opener.open(url, timeout=1.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise RuntimeError("Workbench server did not become ready in time")

        time.sleep(2.0)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--no-proxy-server",
            "--hide-scrollbars",
            "--window-size=1500,940",
            "--virtual-time-budget=5000",
            f"--screenshot={out_png}",
            url,
        ]
        subprocess.run(cmd, check=True, capture_output=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Case 1 (585_599): around frame 322 / 359 (~0.897) where foreground swapped face (Red) & studio passerby (Gray) co-appear!
    c1_mp4 = PRESETS_DIR / "case_1" / "annotated_balanced_5pct.mp4"
    _extract_best_annotated_frame(c1_mp4, ASSETS_DIR / "case1_multiface.png", target_frac=0.895)

    # 2. Case 2 (42.12s localized splice): timeline comparison plot + peak heatmap pair
    shutil.copy2(PRESETS_DIR / "case_2" / "timeline_balanced_5pct.png", ASSETS_DIR / "case2_timeline.png")
    shutil.copy2(PRESETS_DIR / "case_2" / "peak_heatmap_pair.png", ASSETS_DIR / "case2_heatmap.png")

    # 3. Case 3 (Unseen FaceShifter 599_585): annotated frame + heatmap pair
    c3_mp4 = PRESETS_DIR / "case_3" / "annotated_balanced_5pct.mp4"
    _extract_best_annotated_frame(c3_mp4, ASSETS_DIR / "case3_faceshifter.png", target_frac=0.42)
    shutil.copy2(PRESETS_DIR / "case_3" / "peak_heatmap_pair.png", ASSETS_DIR / "case3_heatmap.png")

    # 4. Live 3-Tab Unified Gradio Workbench screenshot
    _capture_workbench_screenshot(ASSETS_DIR / "workbench_3tab.png")

    for p in sorted(ASSETS_DIR.glob("*.png")):
        print(f"[slide_assets] Ready: {p.name} ({p.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
