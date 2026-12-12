"""Create one backup volume tar cleanly via NVMe staging -> hash -> DriveFS copy -> unlink."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

DRIVE_DIR = Path("/content/drive/MyDrive/FaceGuard_DL_Backup_20261212")
STAGE_DIR = Path("/content/tmp_backup")
MANIFEST_PATH = Path("/content/work/drive_backup_manifest.json")


def hash_file(path: Path) -> tuple[int, str, str]:
    h_md5 = hashlib.md5()
    h_sha = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            h_md5.update(chunk)
            h_sha.update(chunk)
    return size, h_md5.hexdigest(), h_sha.hexdigest()


def load_manifest() -> dict:
    if MANIFEST_PATH.is_file():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {"folder": str(DRIVE_DIR), "volumes": {}}


def save_manifest(data: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def run_volume(vol: str) -> None:
    DRIVE_DIR.mkdir(parents=True, exist_ok=True)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    specs: list[tuple[Path, list[str]]] = []
    if vol == "outputs_and_models":
        work = Path("/content/work")
        rels = [
            n
            for n in ("exp_outputs", "gend_vit_b16.onnx", "extract_manifest.json", "status.json", "pipeline.log", "presets", "gallery")
            if (work / n).exists()
        ]
        specs.append((work, rels))
    elif vol == "track_cache_npz":
        specs.append((Path("/content/work"), ["track_cache"]))
    elif vol == "spliced_videos":
        specs.append((Path("/content/work"), ["spliced"]))
    elif vol == "raw_crops_ffpp_train":
        specs.append((Path("/content/keep_crops"), ["ffpp/train"]))
    elif vol == "raw_crops_ffpp_val":
        specs.append((Path("/content/keep_crops"), ["ffpp/val"]))
    elif vol == "raw_crops_ffpp_test":
        ffpp_dir = Path("/content/keep_crops/ffpp")
        others = sorted(
            f"ffpp/{p.name}"
            for p in ffpp_dir.iterdir()
            if p.name not in ("train", "val")
        ) if ffpp_dir.exists() else []
        specs.append((Path("/content/keep_crops"), others))
    elif vol == "raw_crops_dfd":
        specs.append((Path("/content/keep_crops"), ["dfd"]))
    elif vol == "raw_crops_celebdf_spliced":
        kc = Path("/content/keep_crops")
        rels = sorted(p.name for p in kc.iterdir() if p.name not in ("ffpp", "dfd"))
        specs.append((kc, rels))
    else:
        raise ValueError(f"Unknown volume: {vol}")

    tar_name = f"{vol}.tar"
    stage_tar = STAGE_DIR / tar_name
    dst_tar = DRIVE_DIR / tar_name

    manifest = load_manifest()
    prev = manifest["volumes"].get(vol)
    if prev and dst_tar.is_file() and dst_tar.stat().st_size == prev.get("size_bytes"):
        print(f"[{vol}] Already present on Drive ({prev['size_bytes']} bytes), skipping")
        return

    file_count = 0
    tar_cmd = ["tar", "-cf", str(stage_tar)]
    for base, rels in specs:
        if not rels:
            continue
        for r in rels:
            p = base / r
            if p.is_file():
                file_count += 1
            elif p.is_dir():
                file_count += sum(1 for x in p.rglob("*") if x.is_file())
        tar_cmd.extend(["-C", str(base), *rels])

    if file_count == 0:
        print(f"[{vol}] No files matched, skipping")
        return

    if stage_tar.exists():
        stage_tar.unlink()

    print(f"[{vol}] Packing {file_count} files -> {stage_tar} ...", flush=True)
    subprocess.run(tar_cmd, check=True)
    sz, md5_hex, sha_hex = hash_file(stage_tar)

    print(f"[{vol}] Copying {sz / (1024 ** 3):.3f} GB -> {dst_tar} ...", flush=True)
    try:
        shutil.copyfile(stage_tar, dst_tar)
    finally:
        stage_tar.unlink(missing_ok=True)

    got_sz = dst_tar.stat().st_size
    if got_sz != sz:
        raise RuntimeError(f"[{vol}] Size mismatch on DriveFS! expected={sz}, got={got_sz}")

    manifest["volumes"][vol] = {
        "tar_name": tar_name,
        "file_count": file_count,
        "size_bytes": sz,
        "size_gb": round(sz / (1024 ** 3), 3),
        "md5": md5_hex,
        "sha256": sha_hex,
    }
    save_manifest(manifest)
    print(f"[{vol}] Staged & copied OK ({sz / (1024 ** 3):.3f} GB, {file_count} files, md5={md5_hex})", flush=True)


if __name__ == "__main__":
    marker = Path("/tmp/backup_vol.txt")
    vol_arg = os.environ.get("FACEGUARD_BACKUP_VOL", "").strip()
    if not vol_arg and marker.is_file():
        vol_arg = marker.read_text(encoding="utf-8").strip()
    if not vol_arg:
        raise RuntimeError("Missing volume name (set /tmp/backup_vol.txt or FACEGUARD_BACKUP_VOL)")
    run_volume(vol_arg)
