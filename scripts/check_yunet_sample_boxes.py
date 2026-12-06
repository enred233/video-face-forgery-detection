"""Compare saved YuNet detections to 12 independently reviewed original frames."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from evaluate_yunet_ffpp import bbox_iou


def xywh(rect):
    x,y,r,b = rect
    return x,y,r-x,b-y


def check(folder):
    gt = json.loads((folder/'manual_boxes.json').read_text(encoding='utf-8-sig'))['frames']
    grouped = defaultdict(list)
    with (folder/'detections.csv').open(encoding='utf-8',newline='') as f:
        for d in csv.DictReader(f):
            if d['kind']=='original':
                grouped[d['pair'].split('_')[0],int(d['frame'])].append(
                    (float(d['score']),[float(d[k]) for k in ('x','y','w','h')]))
    summary = {}
    with (folder/'visual_review_matches.csv').open('w',newline='',encoding='utf-8') as stream:
        log=csv.writer(stream)
        log.writerow(['threshold','clip','frame','type','matched','match_iou','face_score'])
        for thresh in (0.7,0.8,0.85,0.9):
            cnt=Counter()
            for g in gt:
                clip,idx=g['video_id'],g['frame_index']
                preds=[p for p in grouped[clip,idx] if p[0]>=thresh]
                pairs=[(bbox_iou(xywh(truth['bbox_xyxy']),p[1]),i,j)
                       for i,truth in enumerate(g['faces']) for j,p in enumerate(preds)]
                matched,used={},set()
                for iou,i,j in sorted(pairs,reverse=True):
                    if iou>=0.5 and i not in matched and j not in used:
                        matched[i]=(iou,preds[j][0])
                        used.add(j)
                for i,truth in enumerate(g['faces']):
                    tag=truth['tag']
                    cnt[tag+'_total']+=1
                    cnt[tag+'_hit']+=int(i in matched)
                    log.writerow([thresh,clip,idx,tag,int(i in matched),
                                  *[round(v,4) for v in matched.get(i, (0.,0.))]])
                for j,(score,r) in enumerate(preds):
                    if j in used: continue
                    cx,cy=r[0]+r[2]/2,r[1]+r[3]/2
                    ignored=any(a<=cx<b and c<=cy<d for a,c,b,d in
                                [s['bbox_xyxy'] for s in g.get('ignore_regions',[])])
                    cnt['unmatched_in_ignore_region' if ignored else 'unmatched_outside_ignore_region']+=1
            summary[str(thresh)]=dict(cnt)
    (folder/'visual_review_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary))


if __name__=='__main__':
    check(Path(sys.argv[1]) if len(sys.argv)>1 else Path('outputs/yunet_ffpp_sample'))
