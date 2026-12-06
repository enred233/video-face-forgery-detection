"""Render actual YuNet + DeepfakeBench B4 predictions, with no model inference.

Example: python scripts/render_b4_demo.py --mode all
The renderer reads completed per-clip score CSVs from infer_yunet_b4.py.
Predictions and source/method labels are drawn in separate areas.
"""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'FaceForensics++-sample'
OUT = ROOT / 'outputs' / 'yunet_b4_ffpp'
# Each chapter is chosen by method/ID and time, independent of detector scores.
CHAPTERS = [
    ('Deepfakes', '585_599', 15, 150, '身份替换'),
    ('FaceSwap', '599_585', 45, 150, '身份替换'),
    ('FaceShifter', '585_599', 208, 150, '身份替换'),
    ('Face2Face', '599_585', 105, 150, '表情修改'),
]
W, H = 1280, 560
BOX = (615, 346)
XX, YY = [19, 646], 112
BG = '#102129'
INK = '#f1f5f2'
MUTED = '#a6bbbe'
TEAL = '#5aefd4'
AMBER = '#ffbc70'
FPS = 30


@lru_cache(maxsize=32)
def font(size, bold=False):
    win = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
    opts = [os.environ.get('B4_FONT_BOLD' if bold else 'B4_FONT', ''),
            win / ('msyhbd.ttc' if bold else 'msyh.ttc'),
            '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']
    f = next((p for p in opts if p and Path(p).is_file()), None)
    if f is None:
        raise RuntimeError('Set B4_FONT and B4_FONT_BOLD to paths of CJK fonts.')
    return ImageFont.truetype(str(f), size)


def txt(draw, xy, value, size, color=INK, bold=False, anchor='lt'):
    draw.text(xy, value, font=font(size, bold), fill=color, anchor=anchor)


def input_path(data, method, clip):
    if method == 'original':
        return data / 'original_sequences' / 'youtube' / 'c23' / 'videos' / (clip + '.mp4')
    return data / 'manipulated_sequences' / method / 'c23' / 'videos' / (clip + '.mp4')


def score_table(out, method, clip):
    """One row per detected face. Missing frame numbers mean no detection."""
    path = out / 'scores' / (method + '__' + clip + '.csv')
    by_frame = defaultdict(list)
    with path.open('r', encoding='utf-8-sig', newline='') as fin:
        for row in csv.DictReader(fin):
            if (row['method'], row['clip']) != (method, clip):
                raise ValueError(f'Unexpected clip in {path}: {row}')
            values = tuple(float(row[k]) for k in ('x', 'y', 'w', 'h', 'fake_score'))
            if (not all(map(math.isfinite, values)) or
                    values[2] <= 0 or values[3] <= 0 or not 0 <= values[4] <= 1):
                raise ValueError(f'Invalid face score or bounding box in {path}')
            by_frame[int(row['frame'])].append(values)
    return by_frame


@contextmanager
def source(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot read {path}')
        yield cap
    finally:
        cap.release()


def read(cap, n):
    ok, image = cap.read()
    if not ok:
        raise ValueError(f'Failed to decode frame {n}')
    return image


@lru_cache(maxsize=8192)
def make_tag(score_str, high, full):
    color = AMBER if high else TEAL
    size = 23 if full else 15
    label = ('伪造分数 ' if full else '伪造 ') + score_str
    f = font(size, True)
    w = math.ceil(f.getlength(label)) + (20 if full else 12)
    h = 35 if full else 24
    panel = Image.new('RGB', (w, h), BG)
    d = ImageDraw.Draw(panel)
    d.rectangle((0, 0, 3 if full else 2, h-1), fill=color)
    txt(d, (10 if full else 6, h//2-1), label, size, color, True, 'lm')
    return panel


def overlap(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def annotated_frame(raw, boxes, size=None):
    h, w = raw.shape[:2]
    tw, th = size or (w, h)
    scale = min(tw/w, th/h)
    iw, ih = min(tw, round(w*scale)), min(th, round(h*scale))
    x0, y0 = (tw-iw)//2, (th-ih)//2
    small = cv2.resize(raw, (iw, ih), interpolation=cv2.INTER_AREA) if (iw, ih) != (w, h) else raw
    im = Image.new('RGB', (tw,th), BG)
    im.paste(Image.fromarray(cv2.cvtColor(small,cv2.COLOR_BGR2RGB)), (x0,y0))
    d = ImageDraw.Draw(im)
    score_boxes = []
    for x,y,bw,bh,s in boxes:
        x1 = max(0,min(tw-1,x0+round(x*scale))); y1 = max(0,min(th-1,y0+round(y*scale)))
        x2 = max(x1,min(tw-1,x0+round((x+bw)*scale))); y2 = max(y1,min(th-1,y0+round((y+bh)*scale)))
        color = AMBER if s >= 0.5 else TEAL
        d.rectangle((x1,y1,x2,y2),outline=color,width=3 if size is None else 2)
        score_boxes.append(((x1,y1,x2,y2),s))
    occupied = []
    for box,s in sorted(score_boxes, key=lambda a:(a[0][2]-a[0][0])*(a[0][3]-a[0][1])):
        x1,y1,x2,y2 = box
        tag=make_tag(f'{s:.3f}',s >= .5,size is None)
        sw,sh=tag.size
        proposals=[(x1,y1-sh),(x2-sw+1,y1-sh),(x1,y2+1),(x2-sw+1,y2+1),
                   (x2+1,y1),(x1-sw,y1),(x1,y1)]
        choices=[]
        for j,(lx,ly) in enumerate(proposals):
            cx=max(0,min(tw-sw,lx));cy=max(0,min(th-sh,ly));q=(cx,cy,cx+sw,cy+sh)
            cost=(10*sum(overlap(q,p) for p in occupied) +
                  sum(overlap(q,b) for b,_ in score_boxes) +
                  2*(abs(lx-cx)+abs(ly-cy)) + 0.05*j)
            choices.append((cost,cx,cy,q))
        _,cx,cy,q=min(choices,key=lambda a:a[0])
        im.paste(tag,(cx,cy));occupied.append(q)
    return im


@contextmanager
def encoder(exe, dest, w, h, fps):
    tmp=dest.with_suffix('.tmp.mp4')
    cmd=[str(exe),'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{w}x{h}','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264',
         '-threads','2','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        yield lambda im:proc.stdin.write(im.tobytes())
        proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError('H.264 export failed')
        tmp.replace(dest)
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        if proc.poll() is None:
            proc.terminate();proc.wait()
        if tmp.exists():tmp.unlink()


def get_encoder():
    options=[os.getenv('FFMPEG_EXE',''), shutil.which('ffmpeg') or '',
             Path.home()/'miniconda3/envs/mdflow-tools/Library/bin/ffmpeg.exe',
             Path.home()/'miniconda3/envs/mdflow-tools/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win64-v4.2.2.exe']
    return next((str(p) for p in options if p and Path(p).is_file()),None)


def preview(dest,n,path):
    with source(dest) as cap:
        cap.set(cv2.CAP_PROP_POS_FRAMES,n)
        frame=read(cap,n)
    Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).save(path,quality=92,subsampling=0)


def render_standalone(args):
    method,clip='Deepfakes','585_599'
    db=score_table(args.out,method,clip)
    dest=args.out/'annotated_deepfakes_585_599.mp4'
    with source(input_path(args.data,method,clip)) as cap:
        w,h,n=(round(cap.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT,cv2.CAP_PROP_FRAME_COUNT))
        fps=cap.get(cv2.CAP_PROP_FPS)
        with encoder(args.ffmpeg,dest,w,h,fps) as write:
            for i in range(n):write(annotated_frame(read(cap,i),db[i]))
    preview(dest,36,args.out/'annotated_preview.jpg')
    print(f'{dest.name}: {n} frames @ {fps:g} fps, {w}x{h}',flush=True)


def shell(chap,method,clip,kind):
    im=Image.new('RGB',(W,H),BG);d=ImageDraw.Draw(im)
    txt(d,(18,16),'逐脸伪造检测',31,INK,True)
    txt(d,(222,29),'YuNet  /  EfficientNet-B4',18,MUTED)
    txt(d,(W-18,26),f'片段 {chap+1:02d} / {len(CHAPTERS):02d}',19,TEAL,True,'rt')
    d.line((19,64,W-19,64),fill='#2d4149')
    txt(d,(XX[0],78),f'原片   /   {clip.split("_")[0]}',22,INK,True)
    txt(d,(XX[1],78),f'{kind}   /   {method}    {clip}',22,INK,True)
    txt(d,(19,484),'框边数值为人脸伪造分数',19,INK,True)
    d.rectangle((302,486,320,501),outline=TEAL,width=3)
    txt(d,(329,483),'低于 0.5',17,MUTED)
    d.rectangle((427,486,445,501),outline=AMBER,width=3)
    txt(d,(454,483),'0.5 及以上',17,MUTED)
    txt(d,(19,523),'左右显示同一时刻。每张脸独立打分，表情修改也可能获得高分。',17,MUTED)
    return im


def render_demo(args):
    dest=args.out/'demo.mp4';timeline=[];written=0
    with encoder(args.ffmpeg,dest,W,H,FPS) as write:
        for k,(m,c,start,length,kind) in enumerate(CHAPTERS):
            o=c.split('_')[0]
            ld=score_table(args.out,'original',o);rd=score_table(args.out,m,c)
            base=shell(k,m,c,kind)
            with source(input_path(args.data,'original',o)) as a,source(input_path(args.data,m,c)) as b:
                if any(abs(v.get(cv2.CAP_PROP_FPS)-FPS)>1e-3 for v in (a,b)):
                    raise ValueError(f'{c} unexpected source FPS')
                if start+length>min(v.get(cv2.CAP_PROP_FRAME_COUNT) for v in (a,b)):
                    raise ValueError(f'{c} source too short')
                for v in (a,b):v.set(cv2.CAP_PROP_POS_FRAMES,start)
                for n in range(start,start+length):
                    canvas=base.copy()
                    canvas.paste(annotated_frame(read(a,n),ld[n],BOX),(XX[0],YY))
                    canvas.paste(annotated_frame(read(b,n),rd[n],BOX),(XX[1],YY))
                    d=ImageDraw.Draw(canvas)
                    txt(d,(W-19,485),f'源视频  {n/FPS:05.2f} s    /    第 {n+1} 帧',18,INK,False,'rt')
                    write(canvas)
            timeline.append(dict(method=m,clip=c,reference=o,kind=kind,
                input_start_frame_0based=start,input_last_frame_0based=start+length-1,
                output_start_frame_0based=written,frame_count=length))
            written+=length
    preview(dest,21,args.out/'preview.jpg')
    (args.out/'demo_chapters.json').write_text(json.dumps(dict(fps=FPS,frames=written,
       method='Fixed source IDs, times and methods; selection did not depend on scores.',
       prediction='Per-face unsmoothed fake softmax score, display threshold 0.5.',
       chapters=timeline),ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'{dest.name}: {written} frames @ {FPS} fps, {W}x{H}',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=DATA)
    ap.add_argument('--out',type=Path,default=OUT)
    ap.add_argument('--ffmpeg',default=get_encoder())
    ap.add_argument('--mode',choices=('all','standalone','demo'),default='all')
    args=ap.parse_args()
    if not args.ffmpeg: raise RuntimeError('Specify --ffmpeg pointing to an H.264-capable binary.')
    args.out.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    if args.mode in ('standalone','all'): render_standalone(args)
    if args.mode in ('demo','all'): render_demo(args)


if __name__=='__main__':main()
