"""Fast parallel downloader for FF++ c23, Google DFD c23, Celeb-DF-v2, and pretrained weights on Colab A100."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import cv2
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from data_tools.splits import get_ffpp_clip_split_map

FFPP_BASE_URL = "https://kaldir.vc.in.tum.de/faceforensics/v3/"
B4_URL = "https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.1/effnb4_best.pth"
B4_SHA256 = "74cbd82d7be1bf5e6adec717824274a95b4509b02e1e78401608d32b3cbeaf0f"
BUFFALO_L_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
CELEBDF_FILE_ID = "1iLx76wsbi9itnkxSqz9BVBl4ZvnbIazj"
CELEBDF_URL = f"https://drive.usercontent.google.com/download?id={CELEBDF_FILE_ID}&export=download&confirm=t"

_thread_local = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        retry = Retry(
            total=4,
            backoff_factor=0.6,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=retry)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _thread_local.session = sess
    return sess


def _is_valid_video(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    cap = cv2.VideoCapture(str(path))
    ok = cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) > 0
    cap.release()
    return bool(ok)


def _download_one_video(url: str, dest: Path, verify_cv: bool = True) -> str:
    if dest.is_file() and (not verify_cv or _is_valid_video(dest)):
        return "skipped"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    sess = _get_session()
    with sess.get(url, stream=True, timeout=(15, 60)) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
    if verify_cv and not _is_valid_video(tmp):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Corrupted video downloaded from {url}")
    tmp.replace(dest)
    return "downloaded"


def _download_batch(tasks: list[tuple[str, Path]], max_workers: int, label: str) -> dict[str, int]:
    counts = {"downloaded": 0, "skipped": 0, "failed": 0}
    total = len(tasks)
    if total == 0:
        return counts
    print(f"[download:{label}] Starting {total} files with {max_workers} workers...", flush=True)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_download_one_video, url, dst): (url, dst) for url, dst in tasks}
        done = 0
        for fut in as_completed(futs):
            done += 1
            url, dst = futs[fut]
            try:
                status = fut.result()
                counts[status] += 1
            except Exception as exc:
                counts["failed"] += 1
                print(f"[download:{label}] WARN failed {url}: {exc}", flush=True)
            if done % 250 == 0 or done == total:
                print(f"[download:{label}] {done}/{total} -> {counts}", flush=True)
    return counts


def download_weights(weights_dir: Path, hf_home: Path) -> dict[str, str]:
    """Download B4, ArcFace (w600k_r50.onnx), CLIP ViT-B/16, ViT-L/14, and official GenD_CLIP_L_14."""
    weights_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_home)

    # 1. DeepfakeBench EfficientNet-B4
    b4_path = weights_dir / "effnb4_best.pth"
    if not b4_path.is_file() or hashlib.sha256(b4_path.read_bytes()).hexdigest() != B4_SHA256:
        tmp = b4_path.with_suffix(".part")
        with requests.get(B4_URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for ch in r.iter_content(1024 * 1024):
                    if ch:
                        f.write(ch)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != B4_SHA256:
            raise RuntimeError("B4 SHA-256 mismatch")
        tmp.replace(b4_path)
    print(f"[weights] effnb4_best.pth ready ({b4_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    # 2. InsightFace buffalo_l -> w600k_r50.onnx
    arc_path = weights_dir / "w600k_r50.onnx"
    if not arc_path.is_file():
        zip_path = weights_dir / "buffalo_l.zip"
        with requests.get(BUFFALO_L_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            with zip_path.open("wb") as f:
                for ch in r.iter_content(1024 * 1024):
                    if ch:
                        f.write(ch)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extract("w600k_r50.onnx", weights_dir)
        zip_path.unlink(missing_ok=True)
    print(f"[weights] w600k_r50.onnx ready ({arc_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    # 3. HuggingFace CLIP backbones
    from transformers import CLIPVisionModel

    print("[weights] Fetching openai/clip-vit-base-patch16...", flush=True)
    CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16", use_safetensors=False)
    print("[weights] Fetching openai/clip-vit-large-patch14...", flush=True)
    CLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14")

    # 4. Official yermandy/GenD_CLIP_L_14 (reference anchor)
    gend_ref_status = "not_checked"
    try:
        from huggingface_hub import snapshot_download

        snap_dir = snapshot_download(
            repo_id="yermandy/GenD_CLIP_L_14",
            local_dir=str(weights_dir / "yermandy_GenD_CLIP_L_14"),
        )
        gend_ref_status = f"ok:{snap_dir}"
    except Exception as exc:
        gend_ref_status = f"warn:{exc}"
    print(f"[weights] yermandy/GenD_CLIP_L_14 -> {gend_ref_status}", flush=True)

    return {
        "b4": str(b4_path),
        "arcface": str(arc_path),
        "gend_official": gend_ref_status,
    }


def download_ffpp_and_dfd(datasets_dir: Path) -> dict[str, dict[str, int]]:
    """Download FF++ c23 (5,140 clips) and Google DFD c23 (3,431 clips) via kaldir server."""
    ffpp_root = datasets_dir / "FaceForensics++"
    dfd_root = datasets_dir / "DFD"

    file_pairs = requests.get(FFPP_BASE_URL + "misc/filelist.json", timeout=30).json()
    orig_ids = sorted({str(x).zfill(3) for pair in file_pairs for x in pair})
    pair_stems = []
    for a, b in file_pairs:
        sa, sb = str(a).zfill(3), str(b).zfill(3)
        pair_stems.append(f"{sa}_{sb}")
        pair_stems.append(f"{sb}_{sa}")

    clip_split = get_ffpp_clip_split_map()
    test_pair_stems = [s for s in pair_stems if clip_split.get(s) == "test"]

    ffpp_tasks: list[tuple[str, Path]] = []
    for oid in orig_ids:
        rel = f"original_sequences/youtube/c23/videos/{oid}.mp4"
        ffpp_tasks.append((FFPP_BASE_URL + rel, ffpp_root / rel))
    for method in ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"):
        for stem in pair_stems:
            rel = f"manipulated_sequences/{method}/c23/videos/{stem}.mp4"
            ffpp_tasks.append((FFPP_BASE_URL + rel, ffpp_root / rel))
    for stem in test_pair_stems:
        rel = f"manipulated_sequences/FaceShifter/c23/videos/{stem}.mp4"
        ffpp_tasks.append((FFPP_BASE_URL + rel, ffpp_root / rel))

    ffpp_res = _download_batch(ffpp_tasks, max_workers=32, label="FF++_c23")

    # Google DFD c23
    dfd_meta = requests.get(FFPP_BASE_URL + "misc/deepfake_detection_filenames.json", timeout=30).json()
    dfd_tasks: list[tuple[str, Path]] = []
    for name in dfd_meta["actors"]:
        rel = f"original_sequences/actors/c23/videos/{name}.mp4"
        dfd_tasks.append((FFPP_BASE_URL + rel, dfd_root / rel))
    for name in dfd_meta["DeepFakesDetection"]:
        rel = f"manipulated_sequences/DeepFakeDetection/c23/videos/{name}.mp4"
        dfd_tasks.append((FFPP_BASE_URL + rel, dfd_root / rel))

    dfd_res = _download_batch(dfd_tasks, max_workers=16, label="DFD_c23")
    return {"ffpp": ffpp_res, "dfd": dfd_res}


def download_celebdf_v2(datasets_dir: Path) -> dict[str, int | str]:
    """Download and unpack Celeb-DF-v2.zip (9.27 GB), then remove the archive."""
    out_dir = datasets_dir / "Celeb-DF-v2"
    test_list = out_dir / "List_of_testing_videos.txt"
    if test_list.is_file() and (out_dir / "Celeb-real").is_dir() and (out_dir / "Celeb-synthesis").is_dir():
        n_test = len([ln for ln in test_list.read_text().splitlines() if ln.strip()])
        if n_test == 518:
            print("[download:Celeb-DF-v2] Already unpacked and verified (518 test entries).", flush=True)
            return {"status": "skipped", "test_entries": n_test}

    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = datasets_dir / "Celeb-DF-v2.zip"

    # Try direct streaming URL verified on eve Colab A100 (~101 MB/s)
    used_gdown = False
    try:
        with requests.get(CELEBDF_URL, stream=True, timeout=(20, 120)) as resp:
            resp.raise_for_status()
            it = resp.iter_content(chunk_size=1024 * 1024)
            first_chunk = next(it, b"")
            if not first_chunk.startswith(b"PK\x03\x04"):
                raise RuntimeError(f"Non-ZIP header received: {first_chunk[:32]!r}")
            with zip_path.open("wb") as f:
                f.write(first_chunk)
                written = len(first_chunk)
                for ch in it:
                    if ch:
                        f.write(ch)
                        written += len(ch)
        print(f"[download:Celeb-DF-v2] Direct stream complete: {written / 1e9:.3f} GB", flush=True)
    except Exception as exc:
        print(f"[download:Celeb-DF-v2] Direct stream fallback to gdown ({exc})", flush=True)
        used_gdown = True
        import gdown

        gdown.download(id=CELEBDF_FILE_ID, output=str(zip_path), fuzzy=True, quiet=False)

    print("[download:Celeb-DF-v2] Unzipping...", flush=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    zip_path.unlink(missing_ok=True)

    # Handle possible nested Celeb-DF-v2 folder inside zip
    if not test_list.is_file():
        nested = list(out_dir.glob("**/List_of_testing_videos.txt"))
        if nested:
            src_root = nested[0].parent
            for child in src_root.iterdir():
                target = out_dir / child.name
                if not target.exists():
                    child.rename(target)

    if not test_list.is_file():
        raise RuntimeError("Celeb-DF-v2 unzip succeeded but List_of_testing_videos.txt not found")
    n_test = len([ln for ln in test_list.read_text().splitlines() if ln.strip()])
    print(f"[download:Celeb-DF-v2] Ready! test_entries={n_test}, used_gdown={used_gdown}", flush=True)
    return {"status": "downloaded", "test_entries": n_test, "used_gdown": str(used_gdown)}
