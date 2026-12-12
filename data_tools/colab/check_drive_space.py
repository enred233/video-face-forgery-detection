import json
import shutil
from pathlib import Path


def dir_size(p: Path) -> int:
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    total = 0
    for f in p.rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return total


root_du = shutil.disk_usage("/content")
drive_du = shutil.disk_usage("/content/drive")

keep = Path("/content/keep_crops")
keep_breakdown = {}
for sub in ("ffpp/train", "ffpp/val", "ffpp/test", "dfd", "celebdf", "spliced", "presets"):
    keep_breakdown[sub] = round(dir_size(keep / sub) / (1024 ** 3), 2)

info = {
    "content_free_gb": round(root_du.free / (1024 ** 3), 2),
    "drive_total_gb": round(drive_du.total / (1024 ** 3), 2),
    "drive_used_gb": round(drive_du.used / (1024 ** 3), 2),
    "drive_free_gb": round(drive_du.free / (1024 ** 3), 2),
    "datasets_gb": round(dir_size(Path("/content/datasets")) / (1024 ** 3), 2),
    "keep_crops_total_gb": round(sum(keep_breakdown.values()), 2),
    "keep_crops_breakdown_gb": keep_breakdown,
    "exp_outputs_gb": round(dir_size(Path("/content/work/exp_outputs")) / (1024 ** 3), 2),
    "track_cache_gb": round(dir_size(Path("/content/work/track_cache")) / (1024 ** 3), 2),
    "spliced_gb": round(dir_size(Path("/content/work/spliced")) / (1024 ** 3), 2),
}
print(json.dumps(info, indent=2))
