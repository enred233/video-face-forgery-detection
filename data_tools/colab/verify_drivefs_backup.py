import json
import shutil
from pathlib import Path

DRIVE_DIR = Path("/content/drive/MyDrive/FaceGuard_DL_Backup_20261212")
MANIFEST_LOCAL = Path("/content/work/drive_backup_manifest.json")
MANIFEST_REMOTE = DRIVE_DIR / "BACKUP_MANIFEST.json"

manifest = json.loads(MANIFEST_LOCAL.read_text(encoding="utf-8"))
total_bytes = sum(v["size_bytes"] for v in manifest["volumes"].values())
total_files = sum(v["file_count"] for v in manifest["volumes"].values())
manifest["total_size_bytes"] = total_bytes
manifest["total_size_gb"] = round(total_bytes / (1024 ** 3), 3)
manifest["total_archived_files"] = total_files
MANIFEST_LOCAL.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

shutil.copy2(MANIFEST_LOCAL, MANIFEST_REMOTE)

missing = []
mismatched = []
for vol, info in manifest["volumes"].items():
    rp = DRIVE_DIR / info["tar_name"]
    if not rp.is_file():
        missing.append(info["tar_name"])
    elif rp.stat().st_size != info["size_bytes"]:
        mismatched.append((info["tar_name"], info["size_bytes"], rp.stat().st_size))

if missing or mismatched:
    raise RuntimeError(f"Drive backup verification FAILED! missing={missing}, mismatched={mismatched}")

print(
    f"[DRIVE_BACKUP_VERIFIED] {len(manifest['volumes'])} archives | "
    f"{total_files} archived files | {manifest['total_size_gb']} GB | BACKUP_MANIFEST.json OK"
)
print(json.dumps(manifest["volumes"], indent=2))
