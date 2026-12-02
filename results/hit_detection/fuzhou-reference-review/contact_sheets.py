"""Reproduce source-pixel sheets without importing or reading model predictions.

Run from the repository root:
  python -m data.work.fuzhou_full_reference_review.contact_sheets
For expanded views, specify --tag TAG --shot N --radius 10 [--crop L T R B].
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.prepare_stage1 import build_events
from scripts.fetch_tracknetv3 import MATCH4

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag', choices=('1_03_02', '2_02_05', '3_18_17'))
    p.add_argument('--shot', type=int)
    p.add_argument('--radius', type=int, default=5)
    p.add_argument('--crop', type=int, nargs=4)
    args = p.parse_args()
    spec = json.loads((ROOT/'configs/fuzhou2019.json').read_text())
    result = dict(method='Sequential decode of original MP4; original pixels only. Publisher manual ball labels are printed as auxiliary coordinates, never automatic network output.', clips=[])
    for tag, settings in spec['rallies'].items():
        if args.tag and tag != args.tag:
            continue
        video = ROOT/f'data/raw/tracknetv3/Professional/match4/video/{tag}.mp4'
        ball = ROOT/f'data/raw/tracknetv3/Professional/match4/csv/{tag}_ball.csv'
        video_hash, ball_hash = (sha256(path.read_bytes()).hexdigest() for path in (video, ball))
        assert (video_hash, ball_hash) == MATCH4[tag]
        with ball.open(newline='', encoding='utf-8-sig') as stream:
            labels = {int(row['Frame']): row for row in csv.DictReader(stream)}
        events = build_events(spec['match'], tag, settings, ROOT/f'data/raw/shuttleset/set{tag[0]}.csv', spec['fps'])
        cap = cv2.VideoCapture(str(video))
        frames, times = [], []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
            times.append(cap.get(cv2.CAP_PROP_POS_MSEC)/1000)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        assert len(frames) == settings['source_frames']
        assert np.all(np.diff(times) > 0) and abs(fps-25) < 1e-6
        folder = OUT/tag
        folder.mkdir(parents=True, exist_ok=True)
        clip = dict(tag=tag, video=str(video.relative_to(ROOT)), video_sha256=video_hash,
                    publisher_manual_csv=str(ball.relative_to(ROOT)), publisher_manual_csv_sha256=ball_hash,
                    frames=len(frames), fps=fps, source_timestamps_s=times, contacts=[])
        for ev in events:
            if args.shot and ev['shot_index'] != args.shot:
                continue
            f = ev['frame_index']
            selected = list(range(max(0, f-args.radius), min(len(frames), f+args.radius+1)))
            px, py = float(ev['player_x_px']), float(ev['player_y_px'])
            crop = args.crop or [round(px-200), round(py-(330 if py > 450 else 250)), round(px+200), round(py+70)]
            l,t,r,b = crop
            l=max(0,l); t=max(0,t); r=min(frames[0].shape[1],r); b=min(frames[0].shape[0],b)
            tile_w, tile_h = r-l, b-t
            tiles=[]
            for index in selected:
                raw=frames[index][t:b,l:r]
                tile=cv2.copyMakeBorder(raw,44,0,0,0,cv2.BORDER_CONSTANT,value=(22,22,22))
                row=labels.get(index,{})
                cv2.putText(tile,f'{tag} #{ev["shot_index"]} f{index}' + (' OLD' if index==f else ''),(6,17),cv2.FONT_HERSHEY_SIMPLEX,.47,(255,255,255),1,cv2.LINE_AA)
                cv2.putText(tile,f'manual vis={row.get("Visibility")} xy=({row.get("X")},{row.get("Y")})',(6,36),cv2.FONT_HERSHEY_SIMPLEX,.43,(190,220,250),1,cv2.LINE_AA)
                tiles.append(tile)
            context=np.full((tile_h+44,tile_w,3),22,dtype=np.uint8)
            overview=cv2.resize(frames[f],(tile_w,round(tile_w*9/16)))
            context[44:44+overview.shape[0],:]=overview
            cv2.putText(context,f'Full source f{f}; crop {l},{t},{r},{b}',(6,20),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1,cv2.LINE_AA)
            tiles.append(context)
            sheet=np.full((((len(tiles)+3)//4)*(tile_h+44),tile_w*4,3),22,dtype=np.uint8)
            for i,tile in enumerate(tiles):
                row,col=divmod(i,4)
                sheet[row*(tile_h+44):(row+1)*(tile_h+44),col*tile_w:(col+1)*tile_w]=tile
            name=f'contact-{ev["shot_index"]:02d}-old-{f:04d}-r{args.radius}' + ('-custom' if args.crop else '') + '.jpg'
            dest=folder/name
            assert cv2.imwrite(str(dest),sheet,[cv2.IMWRITE_JPEG_QUALITY,97])
            clip['contacts'].append(dict(original_event=ev, reviewed_source_frames=selected,
                crop_ltrb=[l,t,r,b], sheet=str(dest.relative_to(ROOT)), sheet_sha256=sha256(dest.read_bytes()).hexdigest()))
        result['clips'].append(clip)
        print(f'{tag}: {len(clip["contacts"])} contact sheets; video SHA {video_hash}',flush=True)
    suffix='sources' if not args.tag and not args.shot and args.radius==5 else f'sources-{args.tag or "all"}-{args.shot or "all"}-r{args.radius}'
    (OUT/f'{suffix}.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
