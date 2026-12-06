"""Render synchronized FaceForensics++ pairs from YuNet CSV results (no model inference).
Example: python scripts/render_yunet_comparison.py --ffmpeg /path/to/ffmpeg
Requires Python 3.9+, Pillow, numpy, cv2, and an ffmpeg build with libx264.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ("469_481", "481_469", "585_599", "599_585")
INK = "#172b35"; MUTED = "#4c6570"; PAPER = "#f7f8f4"; RULE = "#c3cfca"
GREEN = "#55f29d"; ORANGE = "#ffb540"; DARK = "#10242b"
FONTS = {}
W = 1280
GUTTER, MARGIN = 16, 34
PANEL_W = (W - 2*MARGIN - GUTTER)//2
PANEL_H = round(PANEL_W*9/16)


def font(size, bold=False):
    key = (size, bold)
    if key not in FONTS:
        name = 'msyhbd.ttc' if bold else 'msyh.ttc'
        opts = [os.getenv('YUNET_FONT_BOLD' if bold else 'YUNET_FONT', ''),
                str(Path(os.getenv('WINDIR', 'C:/Windows'))/'Fonts'/name),
                '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']
        path = next((f for f in opts if f and Path(f).is_file()), None)
        if path is None: raise RuntimeError('Set YUNET_FONT and YUNET_FONT_BOLD to CJK fonts.')
        FONTS[key] = ImageFont.truetype(path, size)
    return FONTS[key]


def txt(d, x, y, label, size, color=INK, bold=False):
    d.text((x, y), label, font=font(size, bold), fill=color, anchor='lt')


def legend(d, x, y):
    d.rectangle((x,y+3,x+25,y+20), fill=DARK, outline=GREEN, width=3)
    txt(d,x+34,y+1,'人脸框及检测置信分',19)
    x += 223
    d.rectangle((x,y+3,x+25,y+20), fill=DARK, outline=ORANGE,width=2)
    txt(d,x+34,y+1,'数据集换脸掩膜外接框',19)


def dashed(d, box, color, line=2):
    x,y,ex,ey = box
    for i in range(x,ex,13):
        d.line((i,y,min(i+7,ex),y),fill=color,width=line)
        d.line((i,ey,min(i+7,ex),ey),fill=color,width=line)
    for j in range(y,ey,13):
        d.line((x,j,x,min(j+7,ey)),fill=color,width=line)
        d.line((ex,j,ex,min(j+7,ey)),fill=color,width=line)


def read_csv(p):
    db = defaultdict(lambda: defaultdict(list))
    with p.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            k=(r['pair'],r['kind'])
            n=int(r['frame']); list_at=db[k][n]
            try: x,y,w,h=[float(r[c]) for c in ['x','y','w','h']]; s=float(r['score'])
            except (ValueError,TypeError): continue
            if w>0 and h>0 and s>=.9: list_at.append((x,y,w,h,s))
    for p in PAIRS:
        for k in ('original','swapped'):
            if (p,k) not in db: raise ValueError(f'Missing CSV section: {p} {k}')
    return db


def target_scores(fp):
    scores = {}
    with fp.open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            if r['best_score_at_mask_center'] != '':
                scores[r['pair'], r['kind'], int(r['frame'])] = float(r['best_score_at_mask_center'])
    return scores


def pick_frame(db,p,n,scores):
    # Prefer the middle of the longest run with an empty side, else the frame
    # whose most confident face on either side has the lowest confidence.
    valid=[i for i in range(n) if (p,'original',i) in scores and (p,'swapped',i) in scores]
    if not valid:
        return n//2, '无数据集掩膜可用于选帧，展示中间帧'
    weakest=lambda i:min(scores[p,k,i] for k in ('original','swapped'))
    empty=np.zeros(n,dtype=bool)
    empty[valid]=[weakest(i)<.9 for i in valid]
    if np.any(empty):
        segments=[]; i=0
        while i<n:
            if not empty[i]: i+=1; continue
            j=i+1
            while j<n and empty[j]: j+=1
            segments.append((i,j)); i=j
        a,b=max(segments,key=lambda ab:ab[1]-ab[0])
        return (a+b-1)//2,'配对视频至少一侧检测框未覆盖掩膜中心的最长连续段中点'
    i=min(valid,key=lambda n:(weakest(n),abs(n-len(empty)//2)))
    return i,'掩膜中心被检出时两侧最低目标置信分的帧'


def read(c, frame):
    next_frame=round(c.get(cv2.CAP_PROP_POS_FRAMES))
    if 0<frame-next_frame<=8:
        for _ in range(frame-next_frame): c.grab()
    elif next_frame!=frame:
        c.set(cv2.CAP_PROP_POS_FRAMES,frame)
    ok,img=c.read()
    if not ok: raise ValueError(f'Cannot decode frame {frame}')
    return img


def true_box(mask):
    bw=cv2.cvtColor(mask,cv2.COLOR_BGR2GRAY)
    x,y,w,h=cv2.boundingRect((bw>127).astype('uint8'))
    return (x,y,w,h) if w and h else None


def make_panel(img, boxes, mask=None):
    h,w=img.shape[:2]; scale=min(PANEL_W/w,PANEL_H/h)
    wi,hi=round(w*scale),round(h*scale); dx,dy=(PANEL_W-wi)//2,(PANEL_H-hi)//2
    rgb=cv2.cvtColor(cv2.resize(img,(wi,hi),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
    out=Image.new('RGB',(PANEL_W,PANEL_H),DARK);out.paste(Image.fromarray(rgb),(dx,dy));d=ImageDraw.Draw(out)
    def rect(x,y,ww,hh):
        return tuple(round(t) for t in (max(dx,dx+x*scale), max(dy,dy+y*scale),
          min(dx+wi-1,dx+(x+ww)*scale),min(dy+hi-1,dy+(y+hh)*scale)))
    if mask is not None:
        box=true_box(mask)
        if box is not None:
            # Masks can have a different native resolution. Rescale independently.
            mh,mw=mask.shape[:2]; x,y,bw,bh=box
            dashed(d,rect(x*w/mw,y*h/mh,bw*w/mw,bh*h/mh),ORANGE,3)
    labels=[]
    for x,y,bw,bh,s in boxes:
        x,y,ex,ey=rect(x,y,bw,bh)
        d.rectangle((x,y,ex,ey),outline=GREEN,width=3)
        label=f'{s:.4f}'; tw=int(d.textlength(label,font=font(17,True)))+10
        lx=min(max(0,x),PANEL_W-tw); ly=y-25 if y>=25 else min(PANEL_H-23,ey+1)
        labels.append((lx,ly,tw,label))
    for lx,ly,tw,label in labels:
        d.rectangle((lx,ly,lx+tw,ly+22),fill=DARK)
        txt(d,lx+5,ly+2,label,17,GREEN,True)
    if not boxes:
        d.rectangle((8,8,136,34),fill=DARK)
        txt(d,14,11,'未检出人脸',18,'white',True)
    return out


def pair_caps(root,pair):
    base=root/'manipulated_sequences'/'Deepfakes'
    a=root/'original_sequences'/'youtube'/'c23'/'videos'/(pair.split('_')[0]+'.mp4')
    b=base/'c23'/'videos'/(pair+'.mp4')
    m=base/'masks'/'videos'/(pair+'.mp4')
    cs=[cv2.VideoCapture(str(path)) for path in (a,b,m)]
    if not all(c.isOpened() for c in cs): raise RuntimeError(f'Cannot read source videos for {pair}')
    return cs


def render_panels(cs,frame,pair,db):
    a,b,m=[read(c,frame) for c in cs]
    return make_panel(a,db[pair,'original'][frame]),make_panel(b,db[pair,'swapped'][frame],m)


def put_row(sheet,y,ps,p,idx,n,fps,note=''):
    d=ImageDraw.Draw(sheet); left,right=MARGIN,MARGIN+PANEL_W+GUTTER
    txt(d,left,y,'原片  /  '+p.split('_')[0],22,bold=True)
    if note: txt(d,left+156,y+3,note,17,MUTED)
    txt(d,right,y,'换脸片  /  '+p,22,bold=True)
    label=f'{idx/fps:.2f} s   ·   帧 {idx} / {n-1}'
    tw=d.textlength(label,font=font(18));txt(d,W-MARGIN-tw,y+2,label,18,MUTED)
    for x,i in [(left,0),(right,1)]: sheet.paste(ps[i],(x,y+35))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=ROOT/'data'/'FaceForensics++-sample')
    ap.add_argument('--out',type=Path,default=ROOT/'outputs'/'yunet_ffpp_sample')
    ap.add_argument('--seconds',type=float,default=4.0)
    ap.add_argument('--fps',type=int,default=15)
    ap.add_argument('--ffmpeg',default=shutil.which('ffmpeg') or os.getenv('FFMPEG_EXE') or
        str(Path.home()/'miniconda3/envs/mdflow-tools/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win64-v4.2.2.exe'))
    args=ap.parse_args()
    if not (args.out/'summary.json').is_file():raise RuntimeError('Await the completed detector summary.')
    db=read_csv(args.out/'detections.csv'); scores=target_scores(args.out/'frames.csv')
    ROW=35+PANEL_H+35
    sheet=Image.new('RGB',(W,147+5*ROW+28),PAPER);d=ImageDraw.Draw(sheet)
    txt(d,MARGIN,21,'同一帧的人脸检测对照',36,bold=True)
    txt(d,MARGIN,73,'FaceForensics++  /  四组原片与换脸片   ·   第三组展示两个时刻   ·   YuNet 阈值 0.90',19,MUTED)
    legend(d,MARGIN,111);txt(d,650,112,'框边数值仅表示人脸检测置信度，不判断换脸。',18,MUTED)
    H=508
    stage=args.out/'.paired_detection.tmp.mp4'; output=args.out/'paired_detection.mp4'
    cmd=[args.ffmpeg,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(args.fps),'-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(stage)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    specs=[]; sheet_row=0
    try:
        for j,p in enumerate(PAIRS):
            cs=pair_caps(args.data,p)
            try:
                n=min(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in cs);fps=cs[0].get(cv2.CAP_PROP_FPS)
                idx,reason=pick_frame(db,p,n,scores)
                if p=='585_599':
                    selected=[(36,'原片左侧背景人脸低于阈值'),(322,'原片左侧背景人脸达到阈值')]
                    reason='同一左侧背景人脸在前后两个时刻跨过检测阈值'
                else:
                    selected=[(idx,'')]
                clips=[]; examples=[]
                for chosen,note in selected:
                    ps=render_panels(cs,chosen,p,db)
                    put_row(sheet,150+sheet_row*ROW,ps,p,chosen,n,fps,note)
                    sheet_row+=1
                    duration=args.seconds/len(selected)
                    start=max(0,min(chosen-round(duration*fps/2),n-round(duration*fps)))
                    inds=[start+round(k*fps/args.fps) for k in range(round(duration*args.fps))]
                    inds=[i for i in inds if i<n]
                    clips.extend((i,si) for si,i in enumerate(inds))
                    examples.append(dict(selected_frame=chosen,label=note,source_start_inclusive=inds[0],source_last_displayed=inds[-1],frames=len(inds),face_counts={k:len(db[p,k][chosen]) for k in ('original','swapped')}))
                specs.append(dict(pair=p,selection=reason,source_fps=fps,output_frames=len(clips),examples=examples))
                for i,offset in clips:
                    canvas=Image.new('RGB',(W,H),PAPER);v=ImageDraw.Draw(canvas)
                    txt(v,MARGIN,14,'视频人脸检测对照',28,bold=True)
                    txt(v,312,22,f'YuNet    /    阈值 0.90    /    片段 {j+1} of {len(PAIRS)}',17,MUTED)
                    ps=render_panels(cs,i,p,db);put_row(canvas,65,ps,p,i,n,fps,'观察画面左侧的背景侧脸' if p=='585_599' else '')
                    legend(v,MARGIN,H-46);txt(v,650,H-45,'框边数值仅表示检出人脸的置信度，不判断换脸。',18,MUTED)
                    proc.stdin.write(canvas.tobytes())
            finally:
                for c in cs:c.release()
        proc.stdin.close()
        if proc.wait()!=0: raise RuntimeError('ffmpeg exited unsuccessfully')
    finally:
        if proc.stdin and not proc.stdin.closed:proc.stdin.close()
        if proc.poll() is None:proc.terminate();proc.wait()
    stage.replace(output)
    sheet.save(args.out/'contact_sheet.jpg',quality=91,optimize=True,subsampling=0)
    (args.out/'visualization_frames.json').write_text(json.dumps(dict(selection_note='Contact sheet selects challenging frames; two views of 585_599 illustrate the threshold effect on a background face. All boxes use the same threshold. Mask boxes are derived from the complete foreground at gray >127, not model predictions.',output_fps=args.fps,segments=specs),ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
