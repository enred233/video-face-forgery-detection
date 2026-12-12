"""Pack precomputed ArcFace per-frame `e_t` arrays for `dfd`, `celebdf`, and `preset_case2`
from `D:\dl_track_cache\npz\` into `et_only.tar.gz` so Colab Stage 2 skips CPU ArcFace completely.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import tarfile
import time

import numpy as np

from src.config import CACHE_ROOT


def pack_et_only(npz_root: Path, out_tar_gz: Path) -> None:
    t0 = time.time()
    records = json.loads((npz_root / "track_index.json").read_text(encoding="utf-8"))
    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    packed = 0
    with tarfile.open(out_tar_gz, "w:gz", compresslevel=3) as tf:
        for r in records:
            if r["dataset"] not in ("dfd", "celebdf", "preset_case2"):
                continue
            rel = r["track_npz"].replace("\\", "/")
            src_p = npz_root / rel
            if not src_p.is_file():
                continue
            with np.load(src_p, allow_pickle=False) as d:
                et_dict = {k: d[k].astype(np.float16) for k in d.files if k.endswith("_e_t")}
            if not et_dict:
                continue
            buf = io.BytesIO()
            np.savez(buf, **et_dict)
            raw = buf.getvalue()
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))
            packed += 1
    mb = out_tar_gz.stat().st_size / (1024**2)
    print(f"[pack_et_only] Packed {packed} e_t files -> {out_tar_gz} ({mb:.2f} MB in {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    pack_et_only(
        npz_root=CACHE_ROOT / "npz",
        out_tar_gz=CACHE_ROOT / "v2_cloud_transfer" / "et_only.tar.gz",
    )
