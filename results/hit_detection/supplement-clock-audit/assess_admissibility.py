from pathlib import Path
from fractions import Fraction
from collections import Counter
import hashlib
import json
from datetime import datetime, timezone

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
def read(p): return json.loads(p.read_text(encoding='utf8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj): (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf8',newline='\n')
def rat(f): return {'numerator':f.numerator,'denominator':f.denominator,'approx':float(f)}
frames=read(OUT/'decoded-video-frames.json')
audio=read(OUT/'decoded-audio-frames.json')
packets=read(OUT/'demux-packets.json')
container=read(OUT/'container-sample-tables.json')
comparison=read(OUT/'clock-comparison.json')
pixel=read(ROOT/'results/hit_detection/supplement-source-audit/sample-pixel-review.json')
oldclock=read(ROOT/'results/hit_detection/supplement-source-audit/sample-native-clock.json')
assert [f['pts'] for f in frames]==[f['pts'] for f in oldclock]
assert comparison['video_pts_demux_decoded_multisets_equal']
assert comparison['audio_pts_demux_decoded_equal']
assert not comparison['audio_decoded_noncontiguous_steps']
audio_start=Fraction(audio[0]['pts'],44100)
audio_end=Fraction(audio[-1]['pts']+audio[-1]['samples'],44100)
duration=Fraction(3600,90000)
counts=Counter(f['pts'] for f in frames)

# Clock-only selection: remove every globally duplicated PTS, split on every
# non-40ms step, keep non-singleton runs, and require a full nominal frame span
# to be covered by the continuous original audio timeline. Never use hit labels
# to construct the ranges. Retain original timestamps without interpolation.
runs=[];current=[]
for f in frames:
    t=Fraction(f['pts'],90000)
    valid=counts[f['pts']]==1 and audio_start<=t and t+duration<=audio_end
    if not valid:
        if current:runs.append(current)
        current=[]
        continue
    if current and (f['frame']!=current[-1]['frame']+1 or f['pts']-current[-1]['pts']!=3600):
        runs.append(current);current=[]
    current.append(f)
if current:runs.append(current)
runs=[r for r in runs if len(r)>=2]
assert [(r[0]['frame'],r[-1]['frame']) for r in runs]==[(1,122),(125,245),(249,279)]

mapping=[]
for i,run in enumerate(runs):
    ptslist=[]
    for f in run:
        t=Fraction(f['pts'],90000)
        audio_coordinate=(t-audio_start)*44100
        ptslist.append({'source_frame':f['frame'],'source_video_pts':f['pts'],'source_video_time_base':[1,90000],'container_time_s':float(t),'native_audio_sample_coordinate_relative_to_first_decoded_sample':rat(audio_coordinate)})
    mapping.append({'segment_id':i,'source_frame_range_inclusive':[run[0]['frame'],run[-1]['frame']],'container_pts_range_inclusive':[run[0]['pts'],run[-1]['pts']],'container_time_range_inclusive_s':[run[0]['pts']/90000,run[-1]['pts']/90000],'nominal_last_frame_span_end_s':run[-1]['pts']/90000+.04,'frame_count':len(run),'timestamps_modified':False,'frames':ptslist})
write('candidate-segments-source-mapping.json',{'status':'clock-audit proposal only; no training performed','source_video':pixel['video'],'source_video_sha256':pixel['video_sha256'],'selection':'Clock-only criteria in assess_admissibility.py; duplicate PTS removed globally, split at cadence/gaps, discard singleton runs, require full nominal frame span within continuous source audio. No use of hits or acoustic peaks in selection.','audio_origin':{'first_decoded_pts':audio[0]['pts'],'time_base':[1,44100],'container_time_s':rat(audio_start)},'segments':mapping,'use_limits':['Never concatenate across segment gaps or interpolate/rewrite original timestamps.','Mapping is container-level, not validation of true acoustic/visual synchronization.','Fractional audio sample coordinates require declared extraction/resampling conventions; no source timestamp was moved.','The nominal 40ms span is a conservative selection convention, not proof of physical exposure duration.','These segments do not create no-contact labels.','Visual targets are the existing publisher labels plus source-pixel uncertainty; no new certified exact point ground truth.']})

targets=[]
for e in pixel['contacts']:
    f=e['publisher_frame'];lo,hi=e['support_range_inclusive']
    run=next(r for r in runs if r[0]['frame']<=lo<=hi<=r[-1]['frame'])
    targets.append({'publisher_frame':f,'source_pixel_support_range_inclusive':[lo,hi],'source_support_pts':[frames[lo]['pts'],frames[hi]['pts']],'container_support_s':[frames[lo]['pts']/90000,frames[hi]['pts']/90000],'segment_range_inclusive':[run[0]['frame'],run[-1]['frame']],'plus_minus_five_frames_contained':run[0]['frame']<=f-5 and f+5<=run[-1]['frame'],'max_symmetric_context_radius_frames_about_publisher_frame':min(f-run[0]['frame'],run[-1]['frame']-f),'max_context_padding_frames_around_visual_support':min(lo-run[0]['frame'],run[-1]['frame']-hi),'point_label_certified':False})
assert all(t['plus_minus_five_frames_contained'] for t in targets)
contiguous_cover=frames[min(t['source_pixel_support_range_inclusive'][0] for t in targets):max(t['source_pixel_support_range_inclusive'][1] for t in targets)+1]
assert any(b['pts']<=a['pts'] for a,b in zip(contiguous_cover,contiguous_cover[1:]))
source_path=Path(pixel['video'])
assert sha(source_path)==pixel['video_sha256']
summary={
 'created_utc':datetime.now(timezone.utc).isoformat(),
 'source_video':str(source_path),'source_sha256_unchanged':sha(source_path),
 'scope':'Original packet, container sample tables, video decode, and audio decode clocks only; no audio transient file, acoustic fitting, hit network, training, or timestamp rewrite.',
 'tools':{'ffprobe':'Not found in PATH, Anaconda Library/bin, workspace or WinGet package cache. No claim that ffprobe was run.','used':'Existing imageio-ffmpeg FFmpeg 7.1 -dump/-debug_ts for demux packets; showinfo/ashowinfo for decoded frames; independent ISO BMFF stts/ctts/elst/stsc/stco/stsz parser.','equivalence_checks':'All 282 video packet PTS/DTS equal container tables; all 485 audio packet PTS/DTS equal container tables plus the edit-list shift; decoded-video PTS multiset equals packets; audio frame PTS equal packets; single-thread and default-thread video frame/PTS/pixel checksums identical. OpenCV prior PTS sequence also matches.'},
 'anomalies':{'edge_only':False,'interior_example':'Decoded frames 123 and 124 both have PTS 5.00s, between the fourth and fifth publisher contacts.','container_video_zero_duration_sample_indices':[s['sample'] for tr in container['tracks'] if tr['handler']=='vide' for s in tr['samples'] if s['duration']==0],'decoded_keyframes':[f['frame'] for f in frames if f['keyframe']],'source_clock_issues':comparison['video_decoded_non_40ms_steps'],'distinct_payloads':'All packet payload hashes are unique; equal PTS does not mean duplicate source frame.','cause_limit':'Timing defects exist in the source MP4 sample tables and coincide with GOP boundaries. Original intended acquisition/contact clock cannot be reconstructed from this file alone.','empirical_grid_offset_counts_ticks':dict(Counter(f['pts']-3600*f['frame'] for f in frames)),'grid_limit':'A common affine grid fits most frames but is diagnostic only; anomalous frames were not reassigned to that grid.'},
 'audio_clock':{'frames':len(audio),'samples_per_frame':1024,'decoded_samples':sum(f['samples'] for f in audio),'sample_rate':44100,'all_frames_contiguous':True,'first_pts':audio[0]['pts'],'start_s':rat(audio_start),'end_exclusive_s':rat(audio_end),'container_empty_edit':{'duration_movie_units':1746,'movie_timescale':90000,'seconds':rat(Fraction(1746,90000))},'ffmpeg_shift_rounding':'1746 movie ticks / 90000s is represented as 856 audio ticks / 44100s (about 10.43 microseconds difference).','raw_pcm_origin_rule':'At the original 44100Hz decoded rate, sample k maps to container time (856+k)/44100. The raw PCM file itself has no timestamp metadata. Resampled output requires its own block-PTS/rounding audit; no resampled clock is certified here.','existing_audio_reader':'The inspected badminton.audio_hits.read_clocked_pcm already records native-rate audio block PTS and rejects non-monotonic video; no code change is proposed.','acoustic_av_alignment_verified':False,'no_acoustic_fit_performed':True},
 'duration_metadata':{'movie_timescale':container['movie_timescale'],'movie_duration_units':container['movie_duration'],'movie_duration_s':container['movie_duration']/container['movie_timescale'],'tracks':[{'handler':tr['handler'],'timescale':tr['timescale'],'media_header_duration':tr['media_header_duration'],'stts_total_duration':sum(n*d for n,d in tr['stts']),'track_header_duration_movie_units':tr['track_header_duration_movie_units'],'maximum_sample_presentation_end_s':max(s['pts']+s['duration'] for s in tr['samples'])/tr['timescale']} for tr in container['tracks']],'limit':'Header duration, sample presentation endpoint, and audio endpoint are not interchangeable.'},
 'strict_monotonic_contiguous_segment_covering_all_7':False,
 'clock_only_segment_proposal':[{'source_frame_range_inclusive':[r[0]['frame'],r[-1]['frame']],'container_time_range_inclusive_s':[r[0]['pts']/90000,r[-1]['pts']/90000]} for r in runs],
 'seven_hit_coverage':'The first two disjoint proposed segments cover all seven publisher hit labels and their source-pixel support ranges plus +/-5-frame inspection windows. They are not one continuous sample.',
 'target_context_limits':targets,
 'admissibility':{'frame_only_visual_training':'Conditionally usable as future development supervision using original source-frame indices, separate clock-valid segments, and uncertainty ranges; not added to current training by this audit. Existing model context windows must be checked: publisher frame117 has only five right-context frames before the conservative segment ends.','container_synchronized_audio_candidate_extraction':'The preserved per-frame PTS and continuous audio edit-list map permit bounded candidate extraction within each segment. This establishes metadata placement, not acoustic contact synchronization.','multimodal_precise_contact_training':'Still on hold until independent A/V timing evidence and target uncertainty handling are established; do not infer alignment from fitting seven peaks.','independent_accuracy_or_test_use':'Still on hold: unknown match identity, publisher-label review exposure, uncertain single-frame contact labels, and unverified real A/V synchronization.','whole_clip_timestamp_rewrite':'Not performed and not justified by this audit.','concat_segments_or_mean_fps_mapping':'Disallowed.'},
 'artifacts':['container-sample-tables.json','demux-packets.json','decoded-video-frames.json','decoded-audio-frames.json','clock-comparison.json','decoder-thread-check.json','candidate-segments-source-mapping.json','commands.json'],
}
write('admissibility.json',summary)
write('integrity.json',{'source':{'path':str(source_path),'sha256':sha(source_path)},'artifacts':[{'path':p.name,'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='integrity.json' and not p.name.endswith('.stdout.txt')]})
print(json.dumps({'segments':summary['clock_only_segment_proposal'],'targets':targets,'audio':summary['audio_clock'],'admissibility':summary['admissibility']},indent=2))
