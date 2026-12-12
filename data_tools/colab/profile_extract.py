import time
from pathlib import Path
import cv2
import numpy as np
from src.perception.align import align_face_dual
from src.perception.detector import YuNetDetector
from src.perception.quality import compute_quality_6d

v = "/content/datasets/FaceForensics++/manipulated_sequences/Face2Face/c23/videos/620_619.mp4"
ov = "/content/datasets/FaceForensics++/original_sequences/youtube/c23/videos/620.mp4"
det = YuNetDetector("/content/faceguard/models/yunet/face_detection_yunet_2023mar.onnx", 0.85, max_det_dim=720)
cv2.setNumThreads(1)

t0 = time.time()
cap = cv2.VideoCapture(v)
ocap = cv2.VideoCapture(ov)
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
idx = set(np.linspace(0, n - 1, 32, dtype=int).tolist())
t_grab = t_ret = t_det = t_al = 0.0
crops112, crops224 = [], []
for cur in range(n):
    ta = time.time()
    ok = cap.grab()
    ok_o = ocap.grab()
    t_grab += time.time() - ta
    if not ok:
        break
    if cur in idx:
        tb = time.time()
        _, fr = cap.retrieve()
        _, ofr = ocap.retrieve()
        t_ret += time.time() - tb
        tc = time.time()
        faces = det.detect(fr)
        t_det += time.time() - tc
        td = time.time()
        for f in faces:
            al = align_face_dual(fr, f["landmarks_5x2"])
            _ = compute_quality_6d(f["bbox_xywh"], (fr.shape[1], fr.shape[0]), f["det_score"], al["crop_112_rgb"], f["landmarks_5x2"], al["lstsq_residual"])
            crops112.append(al["crop_112_rgb"])
            crops224.append(al["crop_224_rgb"])
        t_al += time.time() - td
cap.release(); ocap.release()
te = time.time()
np.savez_compressed("/tmp/t_cmp.npz", a=np.stack(crops112), b=np.stack(crops224))
t_save_cmp = time.time() - te
tf = time.time()
np.savez("/tmp/t_raw.npz", a=np.stack(crops112), b=np.stack(crops224))
t_save_raw = time.time() - tf
Path("/tmp/t_cmp.npz").unlink(missing_ok=True)
Path("/tmp/t_raw.npz").unlink(missing_ok=True)
print(f"n={n} grab={t_grab:.2f}s ret={t_ret:.2f}s det={t_det:.2f}s align={t_al:.2f}s save_cmp={t_save_cmp:.2f}s save_raw={t_save_raw:.2f}s")
