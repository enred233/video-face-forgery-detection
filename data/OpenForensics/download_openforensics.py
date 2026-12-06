"""Download official OpenForensics files with resumable transfers and MD5 checks."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

import requests

ROOT = Path(__file__).resolve().parent
API = "https://zenodo.org/api/records/5528418"
PRINT_LOCK = threading.Lock()


def log(message):
    with PRINT_LOCK:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def md5_file(path):
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(entry):
    name = entry["key"]
    size = entry["size"]
    expected = entry["checksum"].split(":", 1)[1]
    target = ROOT / name
    partial = ROOT / (name + ".part")
    url = entry["links"]["self"]
    if target.exists():
        if target.stat().st_size == size and md5_file(target) == expected:
            log(f"VERIFIED {name} (existing)")
            return True
        log(f"ERROR {name}: existing file differs; preserved unchanged")
        return False
    for attempt in range(1, 9):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > size:
                raise RuntimeError("partial file larger than expected; preserved")
            if offset < size:
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                with requests.get(url, headers=headers, stream=True, timeout=(30, 90)) as r:
                    r.raise_for_status()
                    if offset and r.status_code != 206:
                        raise RuntimeError("server did not honor resume request; preserved")
                    with partial.open("ab") as f:
                        for chunk in r.iter_content(1024 * 1024):
                            if chunk:
                                f.write(chunk)
            if partial.stat().st_size != size:
                raise RuntimeError(f"size {partial.stat().st_size} != {size}")
            log(f"CHECKING {name}")
            if md5_file(partial) != expected:
                raise RuntimeError("MD5 mismatch; partial preserved")
            os.replace(partial, target)
            log(f"VERIFIED {name} {size} bytes")
            return True
        except Exception as exc:
            log(f"RETRY {name} attempt={attempt}: {exc}")
            if "MD5 mismatch" in str(exc) or "larger than expected" in str(exc):
                break
            time.sleep(min(attempt * 5, 30))
    log(f"FAILED {name}")
    return False


def priority(entry):
    name = entry["key"]
    if name in ("readme.txt", "Val_poly.json", "Val.zip"):
        return (0, name)
    if name.startswith("Train"):
        return (1, name)
    if name.startswith("Test-Dev"):
        return (2, name)
    return (3, name)


def main():
    log("Fetching official Zenodo file manifest")
    response = requests.get(API, timeout=(30, 90))
    response.raise_for_status()
    entries = sorted(response.json()["files"], key=priority)
    manifest = [{"name": e["key"], "size": e["size"], "checksum": e["checksum"]} for e in entries]
    (ROOT / "official_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    success = True
    # Finish higher-priority splits before starting lower-priority ones.
    for group in range(4):
        subset = [e for e in entries if priority(e)[0] == group]
        log(f"START GROUP {group}: {len(subset)} files")
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for ok in pool.map(download, subset):
                success = ok and success
        log(f"END GROUP {group}")
    log("COMPLETE" if success else "INCOMPLETE: check failed files in log")
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
