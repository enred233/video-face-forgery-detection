"""Score every detected face in FF++ c23 sample videos with YuNet + DeepfakeBench B4.

Run from repository root. Dependencies: torch>=2.0, efficientnet-pytorch==0.7.1,
opencv-python(-headless)>=4.8, numpy. Needs no masks/ground truth or network.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from efficientnet_pytorch import EfficientNet


FIELDS = ('method','clip','frame','face_index','x','y','w','h','face_score','fake_score')
TARGET = np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],
                   [41.5493,92.3655],[70.7299,92.2041]], dtype=np.float64)
TARGET = (TARGET * 256. / 112. + 38.4) / 1.3
WEIGHT_SHA256 = '74cbd82d7be1bf5e6adec717824274a95b4509b02e1e78401608d32b3cbeaf0f'


class B4(nn.Module):
    """Exact module hierarchy and forward used by the author's release."""
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.efficientnet = EfficientNet.from_name('efficientnet-b4')
        self.backbone.efficientnet._conv_stem = nn.Conv2d(3,48,3,2,bias=False)
        self.backbone.efficientnet._fc = nn.Identity()
        self.backbone.last_layer = nn.Linear(1792,2)

    def forward(self,x):
        feat = self.backbone.efficientnet.extract_features(x)
        return self.backbone.last_layer(F.adaptive_avg_pool2d(feat,1).flatten(1))


def crop(frame, points):
    # Similarity fit with all five corresponding YuNet points (image-left eye,
    # image-right eye, nose, image-left mouth, image-right mouth). Least squares
    # parameterization [a,b,tx,ty] for [a,-b; b,a] gives the no-reflection fit.
    src = np.asarray(points,dtype=np.float64).reshape(5, 2)
    x,y = src.T
    A = np.zeros((10,4))
    A[0::2] = np.stack([x,-y,np.ones(5),np.zeros(5)],axis=1)
    A[1::2] = np.stack([y,x,np.zeros(5),np.ones(5)],axis=1)
    a,b,tx,ty = np.linalg.lstsq(A,TARGET.ravel(),rcond=None)[0]
    M = np.array([[a,-b,tx],[b,a,ty]])
    return cv2.cvtColor(cv2.warpAffine(frame,M,(256,256)),cv2.COLOR_BGR2RGB)


def get_cache(path,threshold):
    byclip = defaultdict(lambda: defaultdict(list))
    if not path.is_file(): return byclip
    with path.open(encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            key=('original',r['pair'].split('_')[0]) if r['kind']=='original' else ('Deepfakes',r['pair'])
            frames=byclip[key]
            if float(r['score'])>=threshold:
                frames[int(r['frame'])].append(np.array([float(r[a]) for a in ('x','y','w','h')] +
                    [float(r[f'k{i}_{axis}']) for i in range(5) for axis in ('x','y')] + [float(r['score'])]))
    return byclip


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(args.cv_threads)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    digest=hashlib.sha256(args.weights.read_bytes()).hexdigest()
    if digest != WEIGHT_SHA256: raise ValueError("Unexpected B4 weight digest: "+digest)
    net=B4()
    net.load_state_dict(torch.load(args.weights,weights_only=True,map_location='cpu'),strict=True)
    net.backbone.efficientnet.set_swish(memory_efficient=False)
    net.eval().to(memory_format=torch.channels_last)
    backend=args.device
    gpu=None
    first_batch_delta=None
    if backend=='GPU':
        import openvino as ov
        sample=torch.zeros(1,3,256,256).to(memory_format=torch.channels_last)
        traced=torch.jit.trace(net,sample,check_trace=False)
        graph=ov.convert_model(traced,input=[([args.batch,3,256,256],ov.Type.f32)])
        gpu=ov.Core().compile_model(graph,'GPU',{'INFERENCE_PRECISION_HINT':ov.Type.f32,'PERFORMANCE_HINT':'LATENCY'})
        print('Compiled OpenVINO GPU FP32 from strict-loaded PyTorch.',flush=True)
    det=cv2.FaceDetectorYN.create(str(args.yunet),'',(320,320),args.threshold,0.3,5000)
    cache=get_cache(args.cache,args.threshold) if args.cache and args.threshold>=0.65 else {}
    files=[('original',p) for p in (args.data/'original_sequences/youtube/c23/videos').glob('*.mp4')]
    files += [(p.parts[-4],p) for p in (args.data/'manipulated_sequences').glob('*/c23/videos/*.mp4')]
    order={'original':0,'Deepfakes':1,'FaceSwap':2,'FaceShifter':3,'Face2Face':4,'NeuralTextures':5}
    ids=['585','599','469','481']
    files.sort(key=lambda kv:(ids.index(kv[1].stem.split('_')[0]) if kv[1].stem.split('_')[0] in ids else 10,
                              order.get(kv[0],10),str(kv[1])))
    split=args.out/'scores'
    split.mkdir(parents=True,exist_ok=True)
    records=[]
    print(f'Start {len(files)} clips. Torch={torch.__version__} with {args.threads} threads, CV={cv2.__version__}.',flush=True)
    t0=perf_counter()
    for method,path in files:
        key=(method,path.stem)
        outpath=split/f'{method}__{path.stem}.csv'
        meta=outpath.with_suffix('.json')
        if args.resume and outpath.is_file() and meta.is_file():
            old=json.loads(meta.read_text(encoding='utf8'))
            if (old.get('threshold'),old.get('weight_sha256'),old.get('source_size'),old.get('source_mtime_ns'),old.get('device'))==(args.threshold,digest,path.stat().st_size,path.stat().st_mtime_ns,backend):
                records.append(old)
                continue
        t=perf_counter(); faces=idx=frames_with_faces=multiface=0
        pending=[]; rows=[]
        cap=cv2.VideoCapture(str(path))
        if not cap.isOpened(): raise IOError(str(path))
        w,h,declared=(int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT,cv2.CAP_PROP_FRAME_COUNT))
        fps=cap.get(cv2.CAP_PROP_FPS)
        det.setInputSize((w,h))
        def flush():
            nonlocal first_batch_delta
            if not pending: return
            if gpu is None:
                x=torch.from_numpy(np.stack(pending)).permute(0,3,1,2).float().div_(127.5).sub_(1.)
                logits=net(x)
            else:
                x=np.ascontiguousarray(np.stack(pending).transpose(0,3,1,2),dtype='float32')
                x/=127.5
                x-=1
                full=x if len(x)==args.batch else np.concatenate([x,np.repeat(x[-1:],args.batch-len(x),axis=0)])
                logits=torch.from_numpy(gpu([full])[0][:len(x)].copy())
                if first_batch_delta is None:
                    ref=net(torch.from_numpy(x[:4]).to(memory_format=torch.channels_last))
                    first_batch_delta=(ref-logits[:len(ref)]).abs().max().item()
                    if first_batch_delta>1e-3: raise ValueError(f'GPU and PyTorch logits disagree by {first_batch_delta}')
                    print(f'GPU verified on first {len(ref)} face crops; max logit discrepancy {first_batch_delta:.8g}',flush=True)
            prob=logits.softmax(1)[:,1].tolist()
            for row,v in zip(rows,prob):
                if not np.isfinite(v) or not 0<=v<=1: raise ValueError(v)
                writer.writerow([*row,round(v,8)])
            pending.clear()
            rows.clear()
        try:
            with outpath.with_suffix('.part').open('w',encoding='utf8',newline='') as f:
                writer=csv.writer(f)
                writer.writerow(FIELDS)
                while True:
                    ok,frame=cap.read()
                    if not ok: break
                    if key in cache:
                        preds=cache[key].get(idx,[])
                    else:
                        preds=det.detect(frame)[1]
                        if preds is None: preds=[]
                    frames_with_faces+=int(len(preds)>0)
                    multiface+=int(len(preds)>1)
                    for i,p in enumerate(preds):
                        rows.append([method,path.stem,idx,i,*[round(float(v),4) for v in p[:4]],round(float(p[14]),8)])
                        pending.append(crop(frame,p[4:14]))
                        faces+=1
                        if len(pending)>=args.batch: flush()
                    idx+=1
                flush()
                if idx != declared or idx == 0: raise IOError(f'Decoded {idx}/{declared} frames from {path}')
        finally:
            cap.release()
        outpath.with_suffix('.part').replace(outpath)
        rec=dict(method=method,clip=path.stem,path=str(path),width=w,height=h,fps=fps,frames=idx,faces=faces,
                 frames_with_faces=frames_with_faces,multiface_frames=multiface,seconds=round(perf_counter()-t,2),
                 threshold=args.threshold,weight_sha256=digest,source_size=path.stat().st_size,source_mtime_ns=path.stat().st_mtime_ns,
                 device=backend,first_batch_max_absolute_logit_difference=first_batch_delta,
                 boxes='previous full-resolution YuNet outputs' if key in cache else 'new full-resolution YuNet inference')
        meta.write_text(json.dumps(rec,indent=2,ensure_ascii=False),encoding='utf8');records.append(rec)
        print(f'{len(records):2}/{len(files)} {method}:{path.stem} {idx} frames, {faces} faces, {rec["seconds"]} s',flush=True)
    if not records: raise ValueError('No source videos')
    with (args.out/'scores.csv.part').open('w',newline='',encoding='utf8') as dest:
        writer=csv.writer(dest);writer.writerow(FIELDS)
        for r in records:
            with (split/f'{r["method"]}__{r["clip"]}.csv').open(encoding='utf8',newline='') as src:
                reader=csv.reader(src);next(reader);writer.writerows(reader)
    (args.out/'scores.csv.part').replace(args.out/'scores.csv')
    (args.out/'clips.json').write_text(json.dumps(records,indent=2,ensure_ascii=False),encoding='utf8')
    print(f'Complete: {sum(r["frames"] for r in records)} frames / {sum(r["faces"] for r in records)} boxes ({perf_counter()-t0:.1f}s)',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data/FaceForensics++-sample'))
    p.add_argument('--out',type=Path,default=Path('outputs/yunet_b4_ffpp'))
    p.add_argument('--weights',type=Path,default=Path('models/deepfakebench_b4/effnb4_best.pth'))
    p.add_argument('--yunet',type=Path,default=Path('models/yunet/face_detection_yunet_2023mar.onnx'))
    p.add_argument('--cache',type=Path,default=Path('outputs/yunet_ffpp_sample/detections.csv'),help='Previously computed YuNet candidates for original and Deepfakes clips. Pass a non-existent path to disable.')
    p.add_argument('--batch',type=int,default=12)
    p.add_argument('--device',choices=['CPU','GPU'],default='CPU',help='GPU uses optional OpenVINO, with FP32 and a PyTorch parity check.')
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--cv-threads',type=int,default=4)
    p.add_argument('--threshold',type=float,default=0.85)
    p.add_argument('--resume',action='store_true')
    run(p.parse_args())
