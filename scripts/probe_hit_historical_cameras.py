"""Inspect pixels/camera transitions in the seven previously opened ContactTCN clips.

This script never reads hit predictions or runs a hit, ball or pose network.
The inventory's explicit historical-use category is the entire allowlist.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'data/work/hit_historical_camera_audit')
    args=parser.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True)
    path=ROOT/'results/hit_detection/local-video-inventory.json'
    inventory=json.loads(path.read_text(encoding='utf-8'))
    items=[v for v in inventory['videos'] if v['extension']=='.mp4'
           and v['primary_use']=='historical_contacttcn_evaluation']
    if len(items)!=7 or any(v['collection']=='bfmd' for v in items):
        raise ValueError('Historical seven-clip allowlist changed; review scope before running')
    report=dict(scope='Seven explicitly opened historical ContactTCN clips; not a new blind test',
                inventory_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                hit_predictions_read=False, models_run=[], clips=[])
    for item in items:
        video=ROOT/item['path']; sha=hashlib.sha256(video.read_bytes()).hexdigest()
        if sha!=item['sha256']:raise ValueError(f'Source changed: {video}')
        tag='_'.join(video.parts[-4:-2])+'_'+video.stem
        cap=cv2.VideoCapture(str(video)); fps=cap.get(cv2.CAP_PROP_FPS)
        thumbs=[]; distances=[]; mad=[]; previous=None; previous_hist=None
        while True:
            ok,bgr=cap.read()
            if not ok:break
            small=cv2.resize(bgr,(320,180),interpolation=cv2.INTER_AREA)
            hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
            hist=cv2.calcHist([hsv],[0,1],None,[30,16],[0,180,0,256]);cv2.normalize(hist,hist,1,0,cv2.NORM_L1)
            distances.append(0 if previous_hist is None else cv2.compareHist(previous_hist,hist,cv2.HISTCMP_BHATTACHARYYA))
            mad.append(0 if previous is None else float(np.abs(small.astype(float)-previous).mean()/255))
            previous=small;previous_hist=hist;thumbs.append(small)
        cap.release()
        if len(thumbs)!=item['container_frame_count']:raise ValueError('Incomplete decode')
        candidate_frames=np.flatnonzero((np.asarray(distances)>.4)|(np.asarray(mad)>.12)).tolist()
        top_frames=sorted(np.argsort(np.asarray(mad))[max(0,len(mad)-5):].tolist())
        # A full one-second overview plus detailed windows for every threshold crossing.
        sample=sorted(set(range(0,len(thumbs),max(1,round(fps))))|{len(thumbs)-1})
        targets=[('overview',sample)]
        if candidate_frames:
            targets.append(('cut-candidates',sorted({f for c in candidate_frames for f in range(max(0,c-2),min(len(thumbs),c+3))})))
        targets.append(('largest-pixel-changes',sorted({f for c in top_frames for f in range(max(0,c-1),min(len(thumbs),c+2))})))
        sheets=[]
        for name,ids in targets:
            for page,start in enumerate(range(0,len(ids),30)):
                selected=ids[start:start+30]; tiles=[]
                for f in selected:
                    tile=thumbs[f].copy();cv2.putText(tile,f'f{f}  {f/fps:.2f}s',(4,19),0,.5,(0,0,0),3);cv2.putText(tile,f'f{f}  {f/fps:.2f}s',(4,19),0,.5,(255,255,255),1);tiles.append(tile)
                while len(tiles)%5:tiles.append(np.zeros_like(tiles[0]))
                dest=args.output_dir/f'{tag}-{name}-{page:02d}.jpg'
                cv2.imwrite(str(dest),np.vstack([np.hstack(tiles[i:i+5]) for i in range(0,len(tiles),5)]))
                sheets.append(dict(path=str(dest.relative_to(ROOT)),frames=selected))
        stream=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-i',str(video)],capture_output=True,text=True).stderr
        stream=[s.strip() for s in stream.splitlines() if 'Stream #' in s or 'Duration:' in s]
        row=dict(id=tag,video=item['path'],video_sha256=sha,decoded_frames=len(thumbs),fps=fps,
                 duration_s=len(thumbs)/fps,match_group=item['match_group'],historical_provenance=item.get('historical_provenance'),
                 streams=stream,has_audio=any('Audio:' in s for s in stream),
                 candidate_cut_frames=candidate_frames,largest_mad_frames=top_frames,
                 max_mad=float(max(mad)),max_histogram_distance=float(max(distances)),sheets=sheets)
        report['clips'].append(row)
        print(tag,len(thumbs),'audio',row['has_audio'],'cuts',candidate_frames,flush=True)
    (args.output_dir/'pixel-audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
