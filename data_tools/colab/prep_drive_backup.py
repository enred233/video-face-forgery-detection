import shutil
from pathlib import Path

keep = Path("/content/keep_crops")
if not keep.exists():
    raw = Path("/content/work/raw_crops")
    if raw.exists():
        import subprocess
        subprocess.run(["cp", "-al", str(raw), str(keep)], check=True)
    else:
        raise RuntimeError("Neither /content/keep_crops nor /content/work/raw_crops exists!")

n_keep = sum(1 for f in keep.rglob("*") if f.is_file())
print(f"[prep] Verified /content/keep_crops has {n_keep} files")

for rm_dir in (Path("/content/datasets"), Path("/content/work/transfer")):
    if rm_dir.exists():
        shutil.rmtree(rm_dir, ignore_errors=True)
        print(f"[prep] Removed {rm_dir} to free SSD headroom for DriveFS streaming")

dst_dir = Path("/content/drive/MyDrive/FaceGuard_DL_Backup_20261212")
dst_dir.mkdir(parents=True, exist_ok=True)
free_gb = shutil.disk_usage("/content").free / (1024 ** 3)
print(f"[prep] /content free SSD: {free_gb:.2f} GB | Backup dir: {dst_dir}")
