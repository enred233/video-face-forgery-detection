import time
from pathlib import Path
import numpy as np
from train.cloud_extract import _init_worker, _decode_and_detect_video

p = Path("/content/work/raw_crops/ffpp/train/Face2Face__620_619.npz")
print("Sample size MB:", p.stat().st_size / 1e6)
with np.load(p) as d:
    print("Keys & shapes:", {k: d[k].shape for k in d.files})

t0 = time.time()
_init_worker("/content/faceguard/models/yunet/face_detection_yunet_2023mar.onnx", 0.85)
print("init_worker:", round(time.time() - t0, 3), "s")

t1 = time.time()
res = _decode_and_detect_video({
    "video_id": "bench",
    "video_path": "/content/datasets/FaceForensics++/manipulated_sequences/Face2Face/c23/videos/620_619.mp4",
    "orig_path": "/content/datasets/FaceForensics++/original_sequences/youtube/c23/videos/620.mp4",
    "sample_mode": "uniform32",
    "out_npz": "/tmp/bench_test.npz",
})
print("decode_and_detect:", round(time.time() - t1, 3), "s ->", res)
Path("/tmp/bench_test.npz").unlink(missing_ok=True)
