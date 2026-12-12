"""Pack compact tracklet skeleton (everything in D:\\dl_track_cache\\npz except 768-d z_cls) into a single archive for fast Colab L/14 upgrade without interactive DriveFS OAuth."""

from __future__ import annotations

import json
from pathlib import Path
import tarfile
import io
import time

import numpy as np

from src.config import CACHE_ROOT


def pack_skeleton(npz_root: Path, out_tar_gz: Path) -> None:
    t0 = time.time()
    idx_path = npz_root / "track_index.json"
    records = json.loads(idx_path.read_text(encoding="utf-8"))
    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)

    packed = 0
    with tarfile.open(out_tar_gz, "w:gz", compresslevel=3) as tf:
        # Add track_index.json
        idx_bytes = idx_path.read_bytes()
        ti = tarfile.TarInfo(name="track_index.json")
        ti.size = len(idx_bytes)
        tf.addfile(ti, io.BytesIO(idx_bytes))

        for r in records:
            rel = r["track_npz"].replace("\\", "/")
            src_p = npz_root / rel
            if not src_p.is_file():
                continue
            with np.load(src_p, allow_pickle=False) as d:
                keep_dict = {}
                for k in d.files:
                    # Strip 768-d B/16 z_cls/logits AND bulky 512-d per-frame e_t (recomputed in ~20s via GPU ArcFace on Colab!)
                    if k.endswith(("_z_cls", "_logits_bin", "_logits_type", "_e_t")):
                        continue
                    keep_dict[k] = d[k]
            buf = io.BytesIO()
            np.savez(buf, **keep_dict)
            raw = buf.getvalue()
            info = tarfile.TarInfo(name=rel)
            info.size = len(raw)
            tf.addfile(info, io.BytesIO(raw))
            packed += 1

    mb = out_tar_gz.stat().st_size / (1024**2)
    print(f"[skeleton] Packed {packed} track skeletons -> {out_tar_gz} ({mb:.2f} MB in {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    pack_skeleton(
        npz_root=CACHE_ROOT / "npz",
        out_tar_gz=CACHE_ROOT / "v2_cloud_transfer" / "track_skeleton_no_z.tar.gz",
    )
