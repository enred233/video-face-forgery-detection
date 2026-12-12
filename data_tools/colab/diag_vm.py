import glob
import os
import subprocess
from pathlib import Path

print(subprocess.check_output(["df", "-h", "/content"]).decode())
print(subprocess.check_output(["free", "-h"]).decode())
files = glob.glob("/content/work/raw_crops/**/*.npz", recursive=True)
print("raw_crops npz count:", len(files))
# Show latest 5 modified files with mtime
files_m = sorted(((os.path.getmtime(f), f) for f in files), reverse=True)[:5]
for m, f in files_m:
    print(f"  {m:.0f} {Path(f).name}")
# Check cpu usage via ps
print(subprocess.check_output(["bash", "-c", "ps -eo pid,pcpu,pmem,comm --sort=-pcpu | head -n 16"]).decode())
