import subprocess
from pathlib import Path

src = Path("/content/work/raw_crops")
dst = Path("/content/keep_crops")

if dst.exists():
    n_files = sum(1 for _ in dst.rglob("*") if _.is_file())
    print(f"[PROTECT] /content/keep_crops already exists ({n_files} files).")
elif src.exists():
    subprocess.run(["cp", "-al", str(src), str(dst)], check=True)
    n_files = sum(1 for _ in dst.rglob("*") if _.is_file())
    print(f"[PROTECT] Hardlinked {src} -> {dst} ({n_files} files, 0 extra bytes).")
else:
    print("[WARN] /content/work/raw_crops does not exist!")
