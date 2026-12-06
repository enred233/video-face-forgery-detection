"""Summarize actual B4 face scores on the local FF++ sample (Python stdlib).

Coordinates from Deepfakes masks are only consulted after inference. For other
methods their aligned Deepfakes counterpart gives a foreground location proxy,
not an independent ground-truth annotation. All frame indices are zero-based.
"""
from collections import defaultdict
from pathlib import Path
import csv
import json
import math
import statistics as st


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs' / 'yunet_b4_ffpp'
REFERENCE = ROOT / 'outputs' / 'yunet_ffpp_sample' / 'frames.csv'


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def main():
    centers = defaultdict(dict)
    for r in rows(REFERENCE):
        if r['kind'] == 'original':
            x, y, w, h = (float(r['mask_' + k]) for k in 'xywh')
            if w > 0 and h > 0:
                centers[r['pair'].split('_')[0]][int(r['frame'])] = (x+w/2, y+h/2)
    clipmeta = {(r['method'], r['clip']): r for r in json.loads((OUT / 'clips.json').read_text(encoding='utf-8'))}
    seq = defaultdict(lambda: defaultdict(list))
    for r in rows(OUT / 'scores.csv'):
        x, y, w, h = (float(r[k]) for k in 'xywh')
        p = float(r['fake_score'])
        assert math.isfinite(p) and 0 <= p <= 1 and w > 0 and h > 0
        seq[(r['method'],r['clip'])][int(r['frame'])].append((x,y,w,h,p))
    summary, target = [], {}
    for (method, clip), frames in sorted(seq.items()):
        n = clipmeta[method,clip]['frames']
        ref = {t:c for t,c in centers[clip.split('_')[0]].items() if t < n}
        assert ref and max(frames)<n, (method,clip,n,max(frames))
        fg, ambiguous = {}, 0
        for t, (cx,cy) in ref.items():
            match = [p for (x,y,w,h,p) in frames.get(t,[]) if x<=cx<x+w and y<=cy<y+h]
            if len(match)==1:
                fg[t]=match[0]
            if len(match)>1:
                ambiguous+=1
        target[method,clip] = fg
        values=list(fg.values())
        summary.append(dict(method=method, clip=clip, frames=n, paired_reference_frames=len(ref), frames_with_detections=len(frames),
                    total_boxes=sum(map(len,frames.values())), multi_box_frames=sum(len(v)>1 for v in frames.values()),
                    unique_foreground_matches=len(fg), ambiguous_matches=ambiguous,
                    median_fake_score=round(st.median(values),5) if values else None,
                    frames_fake_at_0_5=sum(p>=0.5 for p in values),
                    foreground_basis='Deepfakes mask center' if method.lower()=='deepfakes' else
                    'paired mask center on synchronized original' if method.lower()=='original' else
                    'proxy from synced Deepfakes mask, not a method-specific annotation'))
    for r in summary:
        ref=target.get(('original',r['clip'].split('_')[0]),{})
        vals=target[r['method'],r['clip']]
        common=sorted(ref.keys() & vals.keys())
        r['paired_frames']=len(common) if r['method']!='original' else None
        r['higher_than_original']=sum(vals[t]>ref[t] for t in common) if r['method']!='original' else None
    (OUT/'foreground_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for r in summary:
        print(r['method'],r['clip'],r['unique_foreground_matches'],r['frames_fake_at_0_5'],r['median_fake_score'],r['paired_frames'],r['higher_than_original'])


if __name__=='__main__':
    main()
