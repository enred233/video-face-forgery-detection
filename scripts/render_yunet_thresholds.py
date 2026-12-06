"""Make a same-frame threshold comparison from saved original-frame detections."""
import csv
from pathlib import Path
import cv2
import numpy as np


def main():
    base=Path('outputs/yunet_ffpp_sample')
    with (base/'detections.csv').open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    panels=[]
    for clip,idx in [('585',36),('481',1)]:
        c=cv2.VideoCapture(f'data/FaceForensics++-sample/original_sequences/youtube/c23/videos/{clip}.mp4')
        c.set(cv2.CAP_PROP_POS_FRAMES,idx)
        ok,img=c.read()
        c.release()
        if not ok: raise RuntimeError('Missing source frame')
        pair=[r for r in rows if r['kind']=='original' and r['pair'].startswith(clip+'_') and int(r['frame'])==idx]
        row=[]
        for thresh in (0.90,0.85):
            panel=cv2.resize(img,(600,338),interpolation=cv2.INTER_AREA)
            for r in pair:
                score=float(r['score'])
                if score<thresh: continue
                x,y,w,h=[float(r[k]) for k in ('x','y','w','h')]
                sx,sy=600/img.shape[1],338/img.shape[0]
                p1=(round(x*sx),round(y*sy));p2=(round((x+w)*sx),round((y+h)*sy))
                cv2.rectangle(panel,p1,p2,(105,240,130),2,cv2.LINE_AA)
                pos=(p1[0],max(16,p1[1]-5))
                for color,thick in [((0,0,0),3),((180,255,190),1)]:
                    cv2.putText(panel,f'{score:.3f}',pos,cv2.FONT_HERSHEY_SIMPLEX,.52,color,thick,cv2.LINE_AA)
            band=np.full((36,600,3),(48,40,28),np.uint8)
            cv2.putText(band,f'Original {clip}  |  frame {idx}  |  detection threshold {thresh:.2f}',(12,24),
                        cv2.FONT_HERSHEY_SIMPLEX,.58,(235,247,244),1,cv2.LINE_AA)
            row.append(np.vstack([band,panel]))
        panels.append(np.hstack(row))
    if not cv2.imwrite(str(base/'threshold_examples.jpg'),np.vstack(panels),[cv2.IMWRITE_JPEG_QUALITY,93]):
        raise RuntimeError('Cannot write preview')


if __name__=='__main__':
    main()
