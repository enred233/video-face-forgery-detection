"""Evaluate YuNet on paired FF++ Deepfakes clips and editing-region masks.

Run from the project root with Python, numpy and opencv-python(-headless) 4.12.
No network calls and no writes to the dataset. Frame indices start at zero.
"""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


THRESHOLDS = (0.7, 0.8, 0.9)


def bbox_iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    inter = max(0, min(x+w, u+s)-max(x, u)) * max(0, min(y+h, v+t)-max(y, v))
    return inter / max(w*h + s*t - inter, 1e-8)


def meta(c):
    return (int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            int(c.get(cv2.CAP_PROP_FRAME_COUNT)), round(c.get(cv2.CAP_PROP_FPS), 5))


def stats():
    return dict(frames=0, scored=0, any_face=0, target_hit=0, additional_boxes=0,
                multi_box_frames=0, longest_target_miss_run=0)


def evaluate(args):
    data, out = args.data, args.out
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(args.threads)
    # NMS is score ordered. Apply the reporting thresholds after the common NMS.
    det = cv2.FaceDetectorYN.create(str(args.model), "", (320, 320), 0.65, 0.3, 5000)
    fake_dir = data / "manipulated_sequences" / "Deepfakes"
    paths = sorted((fake_dir / "c23/videos").glob("*.mp4"))
    if not paths:
        raise ValueError(f"No Deepfakes clips in {fake_dir}")
    report = dict(model=args.model.name, sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                  cv2=cv2.__version__, platform=platform.platform(), input="native resolution",
                  threads=args.threads, thresholds=THRESHOLDS, nms=0.3, reader_candidate_floor=0.65,
                  mask_rule="binary at gray >127; center of nonempty mask bounding rectangle lies inside predicted box",
                  pairs={})
    with (out/'detections.csv').open('w',newline='',encoding='utf-8') as fd, (out/'frames.csv').open('w',newline='',encoding='utf-8') as ff:
        boxes, frames = csv.writer(fd), csv.writer(ff)
        boxes.writerow(['pair','kind','frame','score','x','y','w','h']+[f'k{i}_{a}' for i in range(5) for a in ('x','y')])
        frames.writerow(['pair','kind','frame','mask_x','mask_y','mask_w','mask_h','best_score_at_mask_center','max_box_iou_at_0.90','boxes_at_0.90'])
        for fake in paths:
            pair = fake.stem
            original = data / 'original_sequences/youtube/c23/videos' / (pair.split('_')[0]+'.mp4')
            mask = fake_dir / 'masks/videos' / fake.name
            readers = [cv2.VideoCapture(str(p)) for p in (original, fake, mask)]
            if not all(c.isOpened() for c in readers):
                raise RuntimeError(f'Cannot open the complete triplet {pair}')
            width, height, declared, fps = meta(readers[0])
            if any(meta(c) != meta(readers[0]) for c in readers[1:]):
                raise ValueError(f'Inputs do not match in geometry, length or FPS: {pair}')
            det.setInputSize((width, height))
            counters = {s:{str(t):stats() for t in THRESHOLDS} for s in ('original','swapped')}
            streaks = {(s,t):0 for s in counters for t in THRESHOLDS}
            elapsed, idx = 0.0, 0
            diffs, best_overlap = [], {s:[] for s in counters}
            while True:
                batch = [c.read() for c in readers]
                if not all(ok for ok,_ in batch):
                    if any(ok for ok,_ in batch) or idx != declared:
                        raise RuntimeError(f'Decoding ended early or out of sync at {pair}:{idx} of {declared}')
                    break
                ori, swapped, mask_img = (im for _,im in batch)
                m = (cv2.cvtColor(mask_img,cv2.COLOR_BGR2GRAY)>127).astype('uint8')
                mx,my,mw,mh = mb = cv2.boundingRect(m)
                valid = mw > 0 and mh > 0
                cx, cy = mx+mw*0.5, my+mh*0.5
                if idx % 25 == 0:
                    # Sanity check that the background corresponds between paired clips.
                    diff = cv2.absdiff(ori[::4,::4],swapped[::4,::4])
                    bg = m[::4,::4]==0
                    if bg.any():
                        diffs.append(float(diff[bg].mean()))
                for kind,img in (('original',ori),('swapped',swapped)):
                    t0=perf_counter()
                    _, predictions = det.detect(img)
                    elapsed += perf_counter()-t0
                    rows=[] if predictions is None else predictions.tolist()
                    for r in rows:
                        boxes.writerow([pair,kind,idx,round(r[14],8)]+[round(v,4) for v in r[:14]])
                    def contains(r):
                        return r[0] <= cx < r[0]+r[2] and r[1] <= cy < r[1]+r[3]
                    best = max((r[14] for r in rows if contains(r)), default=0.) if valid else None
                    n90=sum(r[14]>=0.9 for r in rows)
                    iou=max((bbox_iou(r[:4],mb) for r in rows if r[14]>=0.9), default=0.) if valid else None
                    if valid:
                        best_overlap[kind].append(iou)
                    frames.writerow([pair,kind,idx,*mb,None if best is None else round(best,8),None if iou is None else round(iou,4),n90])
                    for t in THRESHOLDS:
                        stat=counters[kind][str(t)]
                        n=sum(r[14]>=t for r in rows)
                        hit=valid and best>=t
                        stat['frames']+=1
                        stat['scored']+=int(valid)
                        stat['any_face']+=int(n>0)
                        stat['target_hit']+=int(hit)
                        stat['multi_box_frames']+=int(n>1)
                        if valid:
                            stat['additional_boxes']+=n-int(hit)  # includes real background faces
                        streaks[kind,t] = streaks[kind,t]+1 if valid and not hit else 0
                        stat['longest_target_miss_run']=max(stat['longest_target_miss_run'],streaks[kind,t])
                idx+=1
            for c in readers: c.release()
            report['pairs'][pair]=dict(width=width,height=height,frames=idx,fps=fps,counts=counters,
                detector_seconds=round(elapsed,3),
                sampled_mean_background_absdiff_0_to_255=round(float(np.mean(diffs)),3) if diffs else None,
                median_edit_bbox_iou_at_090={s:round(float(np.median(v)),4) if v else None for s,v in best_overlap.items()})
            ff.flush();fd.flush()
            print(pair,idx,{s:counters[s]['0.9'] for s in counters},flush=True)
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data/FaceForensics++-sample'))
    p.add_argument('--model',type=Path,default=Path('models/yunet/face_detection_yunet_2023mar.onnx'))
    p.add_argument('--out',type=Path,default=Path('outputs/yunet_ffpp_sample'))
    p.add_argument('--threads',type=int,default=4)
    evaluate(p.parse_args())
