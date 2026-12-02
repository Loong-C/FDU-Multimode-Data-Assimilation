"""Pixel/pose timing diagnostics on exactly the 15 already exposed development clips.

No hit network is loaded. Reference times are used only after visual candidates
have been generated. New unseen-match-v3 files are deliberately not enumerated.
"""

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

from scripts.probe_hit_multimodal import ROOT, clips, read, reference
from badminton.video_rally import read_shuttle


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runs(mask):
    ids = np.flatnonzero(mask)
    return [r for r in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1) if len(r)]


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def exposed_clips():
    corrections = read(ROOT / 'configs/hit-events/development-reference-corrections.json')
    for group, tag, video, _, sha in clips():
        frames, fps = reference(group, tag, corrections)
        yield dict(id=tag, video=video, sha=sha, fps=fps,
                   cache=ROOT / 'data/work/hit_cut_validation' / tag,
                   contact_ranges=[[f, f] for f in frames], confirmed_negative=[])
    for c in read(ROOT / 'configs/hit-events/blind-raw-v2.json')['clips']:
        yield dict(id=c['id'], video=ROOT / c['video'], sha=c['video_sha256'], fps=c['fps'],
                   cache=ROOT / 'data/work/hit_native_v2_frozen' / c['video_sha256'],
                   contact_ranges=[[x['frame'], x['frame']] for x in c['contacts']]
                   + [x['range_inclusive'] for x in c['interval_only_contacts']],
                   confirmed_negative=c['confirmed_no_contact_windows'])


def anatomy(pose, mask):
    """Per-hand within-shot features; derivatives never cross a missing-pose gap/cut."""
    t, xy, quality, height = [pose[k] for k in ('times', 'xy', 'quality', 'height')]
    feat = np.full((len(t), 2, 2, 7), np.nan)
    valid_rows = np.zeros((len(t), 2, 2), bool)
    for side in (0, 1):
        for hand in (0, 1):
            indices = [hand, hand + 2, hand + 4]
            valid = mask & (quality[:, side, indices].min(axis=1) >= .5)
            valid &= np.isfinite(height[:, side]) & np.isfinite(xy[:, side, indices]).all((1, 2))
            for run in runs(valid):
                if len(run) < 5:
                    continue
                p = gaussian_filter1d(xy[run, side][:, indices], .8, axis=0, mode='nearest')
                shoulder, elbow, wrist = p[:, 0], p[:, 1], p[:, 2]
                scale = np.maximum(16, median_filter(height[run, side], size=5, mode='nearest'))
                velocity = np.gradient(wrist - shoulder, t[run], axis=0)
                acceleration = np.gradient(velocity, t[run], axis=0)
                forearm = wrist - elbow
                upperarm = shoulder - elbow
                unit = forearm / np.maximum(np.linalg.norm(forearm, axis=1, keepdims=True), .06 * scale[:, None])
                omega = np.linalg.norm(np.gradient(unit, t[run], axis=0), axis=1)
                cosine = np.sum(forearm * upperarm, axis=1) / np.maximum(
                    np.linalg.norm(forearm, axis=1) * np.linalg.norm(upperarm, axis=1), 1)
                angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
                feat[run, side, hand] = np.column_stack((
                    np.linalg.norm(velocity, axis=1) / scale,
                    np.linalg.norm(acceleration, axis=1) / scale,
                    omega, (shoulder[:, 1] - wrist[:, 1]) / scale,
                    angle, np.gradient(angle, t[run]),
                    np.linalg.norm(wrist - shoulder, axis=1) / scale,
                ))
                valid_rows[run[1:-1], side, hand] = True
    return feat, valid_rows


def candidates(feat, valid, fps):
    """Exploratory kinematic rules, with both hands retained (no racket classifier)."""
    result = {f'extension_{angle}': [] for angle in (120, 140, 160)}
    result['impulse_peaks'] = []
    for side in (0, 1):
        for hand in (0, 1):
            f = feat[:, side, hand]
            impulse = f[:, 0] + .035 * f[:, 1] + .08 * f[:, 2]
            for run in runs(valid[:, side, hand]):
                peaks = find_peaks(impulse[run], prominence=.75, distance=max(1, round(.18 * fps)))[0]
                result['impulse_peaks'] += [dict(frame=int(run[p]), actor=side, hand=hand) for p in peaks]
            for angle in (120, 140, 160):
                # Rising extension crossing, elevated wrist and substantial motion.
                # No event time, shot-end frame or reference side enters this rule.
                crossing = valid[:, side, hand] & (f[:, 4] >= angle)
                crossing &= np.r_[False, f[:-1, 4] < angle] & (f[:, 3] > .08) & (f[:, 0] > .5)
                result[f'extension_{angle}'] += [dict(frame=int(i), actor=side, hand=hand)
                                                for i in np.flatnonzero(crossing)]
    return result


def evaluate(events, item, n):
    frames = sorted({x['frame'] for x in events})
    tolerance = .1 * item['fps'] + 1e-6
    ranges = item['contact_ranges']
    edges = [(max(a-f, 0, f-b), i, j) for i, f in enumerate(frames)
             for j, (a, b) in enumerate(ranges) if max(a-f, 0, f-b) <= tolerance]
    used_f, used_r = set(), set()
    for _, i, j in sorted(edges):
        if i not in used_f and j not in used_r:
            used_f.add(i); used_r.add(j)
    negative = item['confirmed_negative']
    false_in_windows = [f for f in frames if any(w['start_frame'] <= f < w['end_frame_exclusive'] for w in negative)]
    # Old nine have full-clip hit lists, not independently annotated no-contact windows.
    # Keep this weaker label-complement diagnostic distinct from confirmed negatives.
    complement = [f for f in frames if all(max(a-f, 0, f-b) > .2 * item['fps'] for a, b in ranges)]
    return dict(candidates=len(frames), matched=len(used_f), unmatched=len(frames)-len(used_f),
                missed=len(ranges)-len(used_r), frames=frames,
                false_in_confirmed_windows=false_in_windows,
                outside_200ms_reference_guard=complement,
                confirmed_negative_windows=len(negative),
                confirmed_negative_frames=sum(w['end_frame_exclusive']-w['start_frame'] for w in negative))


def shirt_hist(frame, box):
    if not np.isfinite(box).all():
        return None
    x0, y0, x1, y1 = box
    w, h = x1-x0, y1-y0
    left, right = np.clip([int(x0+.2*w), int(x1-.2*w)], 0, frame.shape[1])
    top, bottom = np.clip([int(y0+.2*h), int(y0+.5*h)], 0, frame.shape[0])
    hsv = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] > 50) & (hsv[:, :, 2] > 40)).astype(np.uint8)
    hist = cv2.calcHist([hsv], [0], mask, [30], [0, 180]).ravel()
    return hist / max(hist.sum(), 1)


def outgoing_projection(times, xy, pose, start, side, fps):
    """Sensitivity of an outgoing-flight fit to a fixed first-return arm segment.

    This is a counterexample diagnostic, not a proposed production geometry model:
    the player moves and image-plane flight is not guaranteed to be a parabola.
    """
    anchors=np.flatnonzero(np.isfinite(xy).all(axis=1) & (np.arange(len(xy))>=start))
    if not len(anchors) or (anchors[0]-start)/fps>.5:
        return dict(reason='no outgoing shuttle within 0.5 s')
    first=int(anchors[0]); out=dict(first_visible_frame=first,fits=[])
    anchor_poses=[]
    for hand in (0,1):
        arm=pose['xy'][start,side,[hand,hand+2,hand+4]]
        quality=pose['quality'][start,side,[hand,hand+2,hand+4]].min()
        if np.isfinite(arm).all() and quality>=.5:
            anchor_poses.append((hand,arm[2],1.5*(arm[2]-arm[1])))
    candidates=np.arange(max(0,start-round(.4*fps)),min(first+1,len(xy)))
    for count in (4,6,8,10,12):
        fit_frames=np.arange(first,min(len(xy),first+count))
        if len(fit_frames)!=count or not np.isfinite(xy[fit_frames]).all():
            continue
        for degree in (1,2):
            coeff=np.polynomial.polynomial.polyfit(times[fit_frames]-times[first],xy[fit_frames],degree)
            predicted=np.polynomial.polynomial.polyval(times[candidates]-times[first],coeff).T
            fitted=np.polynomial.polynomial.polyval(times[fit_frames]-times[first],coeff).T
            estimates=[]
            for hand,wrist,extension in anchor_poses:
                fraction=np.clip((predicted-wrist)@extension/max(extension@extension,1),0,1)
                distances=np.linalg.norm(predicted-wrist-fraction[:,None]*extension,axis=1)
                best=int(np.argmin(distances))
                estimates.append(dict(hand=hand,closest_frame=int(candidates[best]),distance_px=float(distances[best])))
            out['fits'].append(dict(degree=degree,fit_frames=fit_frames,
                                    residual_rms_px=float(np.sqrt(np.mean((fitted-xy[fit_frames])**2))),
                                    estimated_intersections=estimates))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data/work/hit_closeup_timing')
    args = parser.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    report = dict(scope='15 already exposed development clips only; v3 unseen six excluded',
                  script_sha256=digest(__file__),
                  dependencies=dict(numpy=np.__version__,opencv=cv2.__version__,
                                    ffmpeg_binary_sha256=digest(imageio_ffmpeg.get_ffmpeg_exe())),
                  reference_sha256={str(p.relative_to(ROOT)):digest(p) for p in (
                      ROOT/'configs/hit-events/blind-raw-v2.json',
                      ROOT/'configs/hit-events/development-reference-corrections.json')},
                  hit_network_used=False, audio_method='Bundled ffmpeg stream inspection',
                  feature_names=['shoulder_relative_speed_per_s','acceleration_per_s2','forearm_omega_per_s',
                                 'wrist_elevation_body_heights','elbow_angle_deg','elbow_angle_speed_deg_s',
                                 'shoulder_wrist_distance_body_heights'],
                  notes=['Exploratory both-hand rules are not a contact detector.',
                         'Thresholds 120/140/160 degrees are a sensitivity sweep, not selected production parameters.',
                         'Pose derivatives are undefined at each valid run endpoint; no across-cut derivative.',
                         'Old nine label-complement negatives differ from the old six explicit reviewed negative windows.'],
                  clips=[])
    for item in exposed_clips():
        if digest(item['video']) != item['sha']:
            raise ValueError(f"Source mismatch {item['id']}")
        stream = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-i', str(item['video'])],
                                capture_output=True, text=True).stderr
        stream = [s.strip() for s in stream.splitlines() if 'Stream #' in s or 'Duration:' in s]
        with np.load(item['cache']/'player_swing_cues.npz') as z:
            cue = {k:z[k] for k in z.files}
        with np.load(item['cache']/'wrist_pose.npz') as z:
            pose = {k:z[k] for k in z.files if k != 'metadata'}
            if json.loads(str(z['metadata']))['video_sha256'] != item['sha']:
                raise ValueError('Pose source mismatch')
        view = cue['main_view'].astype(bool); n = len(view)
        feat, valid = anatomy(pose, view)
        generated = candidates(feat, valid, item['fps'])
        row = dict(id=item['id'], video=str(item['video'].relative_to(ROOT)), video_sha256=item['sha'],
                   frames=n, fps=item['fps'], streams=stream, has_audio=any('Audio:' in s for s in stream),
                   nonmain_runs=[[int(r[0]),int(r[-1])] for r in runs(~view)],
                   sources={str((item['cache']/name).relative_to(ROOT)):digest(item['cache']/name)
                            for name in ('player_swing_cues.npz','wrist_pose.npz')}, closeups=[])
        closepath = ROOT/'data/work/hit_native_v2_development/reproduced-cpu-closeups'/f"{item['id']}-closeup-pose.npz"
        close = None
        if closepath.is_file():
            with np.load(closepath) as z:
                close = {k:z[k] for k in z.files}
            if not np.array_equal(close['view'].astype(bool), ~view):
                raise ValueError('Closeup mask differs')
            cf, cv = anatomy(close, ~view)
            cg = candidates(cf, cv, item['fps'])
            for name in generated:
                generated[name] += cg[name]
            row['sources'][str(closepath.relative_to(ROOT))] = digest(closepath)
            csvpath = args.output_dir/f"{item['id']}-closeup-features.csv"
            with csvpath.open('w',newline='',encoding='utf-8') as file:
                writer = csv.writer(file)
                writer.writerow(['frame','hand','minimum_quality','valid_derivative']+report['feature_names'])
                for f in np.flatnonzero(~view):
                    for hand in (0,1):
                        writer.writerow([f,hand,float(close['quality'][f,0,[hand,hand+2,hand+4]].min()),
                                         bool(cv[f,0,hand])]+plain(cf[f,0,hand]))
            for run in runs(~view):
                a,b=int(run[0]),int(run[-1]); sub = dict(range_inclusive=[a,b],
                    candidates={k:[e for e in es if a<=e['frame']<=b] for k,es in cg.items()},
                    quality_counts=[int((close['quality'][run,0][:,[h,h+2,h+4]].min(axis=1)>=.5).sum())
                                    for h in (0,1)])
                row['closeups'].append(sub)
        # Decode full source; derive appearance identities without reference sides.
        needed = set()
        for sub in row['closeups']:
            a, b = sub['range_inclusive']
            needed.update(range(max(0, a-5), min(n, b+6)))
        cap=cv2.VideoCapture(str(item['video'])); decoded={}; decoded_count=0
        row['native_fps']=cap.get(cv2.CAP_PROP_FPS)
        row['native_image_size']=[int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        if abs(row['native_fps']-item['fps']) > .01:
            raise ValueError('Reference fps differs from source')
        while True:
            ok, frame=cap.read()
            if not ok:break
            if decoded_count in needed:
                decoded[decoded_count] = frame
            decoded_count += 1
        cap.release()
        if decoded_count!=n:raise ValueError('Incomplete native video decode')
        row['decoded_frames']=decoded_count
        if close is not None:
            times, shuttle_xy, _ = read_shuttle(item['cache']/'shuttle.csv')
            row['sources'][str((item['cache']/'shuttle.csv').relative_to(ROOT))] = digest(item['cache']/'shuttle.csv')
            for sub in row['closeups']:
                a,b=sub['range_inclusive']
                hist=[shirt_hist(decoded[f],close['boxes'][f,0]) for f in range(a,b+1)]
                hist=np.mean([h for h in hist if h is not None],axis=0)
                identities=[]
                for name,ids in [('before',range(max(0,a-5),a)),('after',range(b+1,min(n,b+6)))]:
                    distances=[]
                    for side in (0,1):
                        hh=[shirt_hist(decoded[f],cue['boxes_px'][f,side]) for f in ids]
                        hh=[h for h in hh if h is not None]
                        distances.append(cv2.compareHist(hist.astype(np.float32),np.mean(hh,axis=0).astype(np.float32),cv2.HISTCMP_BHATTACHARYYA) if hh else np.nan)
                    identities.append(dict(anchor=name,distances_far_near=distances,
                                           preferred_actor=int(np.argmin(distances))))
                sub['shirt_appearance_identity']=identities
                if b+1<n:
                    side=identities[-1]['preferred_actor']
                    sub['outgoing_backprojection_sensitivity']=outgoing_projection(
                        times,shuttle_xy,pose,b+1,side,item['fps'])
        row['candidate_evaluation']={name:evaluate(events,item,n) for name,events in generated.items()}
        report['clips'].append(row)
        print(item['id'], 'audio',row['has_audio'],'nonmain',row['nonmain_runs'],flush=True)
    report['summary']={name:{key:sum(c['candidate_evaluation'][name][key] for c in report['clips'])
                            for key in ('candidates','matched','unmatched','missed')}
                       for name in report['clips'][0]['candidate_evaluation']}
    for name in report['summary']:
        report['summary'][name]['false_in_confirmed_windows']=sum(len(c['candidate_evaluation'][name]['false_in_confirmed_windows']) for c in report['clips'])
    (args.output_dir/'report.json').write_text(json.dumps(plain(report),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(report['summary'],indent=2))


if __name__ == '__main__':
    main()
