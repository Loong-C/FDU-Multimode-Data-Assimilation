from pathlib import Path
from fractions import Fraction
from collections import Counter, defaultdict
import hashlib
import json
import re
import struct

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SRC = ROOT / 'data/raw/hit-detection-supplement/am_singles/match_china2/rally_video/singles0.mp4'
data = SRC.read_bytes()

def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf8', newline='\n')

def u32(b, at=0): return struct.unpack_from('>I', b, at)[0]
def i32(b, at=0): return struct.unpack_from('>i', b, at)[0]
def u64(b, at=0): return struct.unpack_from('>Q', b, at)[0]
def i64(b, at=0): return struct.unpack_from('>q', b, at)[0]

def boxes(start, end):
    at = start
    while at + 8 <= end:
        size, kind = struct.unpack_from('>I4s', data, at)
        header = 8
        if size == 1:
            size = u64(data, at+8); header = 16
        elif size == 0:
            size = end-at
        assert size >= header and at+size <= end, (at, size, kind, end)
        yield {'type':kind.decode('latin1'), 'offset':at, 'size':size, 'payload':at+header, 'end':at+size}
        at += size
    assert at == end

def children(box): return list(boxes(box['payload'], box['end']))
def child(box, kind): return next((b for b in children(box) if b['type'] == kind), None)
def payload(box): return data[box['payload']:box['end']]
def table(box, columns, signed_last=False):
    if not box: return []
    b=payload(box); n=u32(b,4); size=4*columns
    return [[(i32(b,8+i*size+4*j) if signed_last and j==columns-1 else u32(b,8+i*size+4*j)) for j in range(columns)] for i in range(n)]

tops=list(boxes(0,len(data)))
moov=next(b for b in tops if b['type']=='moov')
mvhd=payload(child(moov,'mvhd'))
movie_scale=u32(mvhd,20 if mvhd[0] else 12)
movie_duration=u64(mvhd,24) if mvhd[0] else u32(mvhd,16)
tracks=[]
for tr in [b for b in children(moov) if b['type']=='trak']:
    tkhd=payload(child(tr,'tkhd'))
    mdia=child(tr,'mdia'); mdhd=payload(child(mdia,'mdhd'))
    hdlr=payload(child(mdia,'hdlr'))
    scale=u32(mdhd,20 if mdhd[0] else 12)
    kind=hdlr[8:12].decode('latin1')
    stbl=child(child(mdia,'minf'),'stbl')
    stts=table(child(stbl,'stts'),2)
    ctts_box=child(stbl,'ctts')
    ctts=table(ctts_box,2,signed_last=bool(ctts_box and payload(ctts_box)[0]==1))
    stsz=payload(child(stbl,'stsz')); default_size=u32(stsz,4); n=u32(stsz,8)
    sizes=[default_size]*n if default_size else [u32(stsz,12+4*i) for i in range(n)]
    stsc=table(child(stbl,'stsc'),3)
    co=child(stbl,'stco') or child(stbl,'co64'); cb=payload(co)
    offsets=[(u64(cb,8+8*i) if co['type']=='co64' else u32(cb,8+4*i)) for i in range(u32(cb,4))]
    sync={r[0]-1 for r in table(child(stbl,'stss'),1)}
    deltas=[v for count,v in stts for _ in range(count)]
    composition=[v for count,v in ctts for _ in range(count)] if ctts else [0]*n
    assert len(deltas)==len(composition)==len(sizes)==n
    samples=[]; ndx=0; dts=0; sc_idx=0
    for ci,coff in enumerate(offsets,1):
        while sc_idx+1<len(stsc) and stsc[sc_idx+1][0]<=ci: sc_idx+=1
        for _ in range(stsc[sc_idx][1]):
            size=sizes[ndx]; chunk=data[coff:coff+size]
            assert len(chunk)==size
            samples.append({'sample':ndx,'offset':coff,'bytes':size,'dts':dts,'cts_offset':composition[ndx],'pts':dts+composition[ndx],'duration':deltas[ndx],'sync':ndx in sync,'sha256':hashlib.sha256(chunk).hexdigest()})
            coff+=size;dts+=deltas[ndx];ndx+=1
    assert ndx==n
    edts=child(tr,'edts');elst=child(edts,'elst') if edts else None;edits=[]
    if elst:
        b=payload(elst);version=b[0]; step=20 if version else 12
        for i in range(u32(b,4)):
            at=8+i*step
            duration=u64(b,at) if version else u32(b,at)
            media=i64(b,at+8) if version else i32(b,at+4)
            rate=struct.unpack_from('>hh',b,at+(16 if version else 8))
            edits.append({'segment_duration_movie_units':duration,'segment_duration_s':duration/movie_scale,'media_time':media,'media_rate':list(rate)})
    tracks.append({'track_id':u32(tkhd,20 if tkhd[0] else 12),'handler':kind,'timescale':scale,'media_header_duration':u64(mdhd,24) if mdhd[0] else u32(mdhd,16),'track_header_duration_movie_units':u64(tkhd,28) if tkhd[0] else u32(tkhd,20),'sample_count':n,'stts':stts,'ctts_version':payload(ctts_box)[0] if ctts_box else None,'ctts':ctts,'edits':edits,'samples':samples})

write('container-sample-tables.json',{'source_sha256':hashlib.sha256(data).hexdigest(),'movie_timescale':movie_scale,'movie_duration':movie_duration,'top_boxes':tops,'tracks':tracks})

packet_log=(OUT/'packet-dump.log').read_text(encoding='utf8',errors='replace')
packets=defaultdict(list)
for m in re.finditer(r'demuxer -> ist_index:0:(\d+) type:(\w+) pkt_pts:(-?\d+) pkt_pts_time:([^ ]+) pkt_dts:(-?\d+) pkt_dts_time:([^ ]+) duration:(-?\d+) duration_time:([^\s]+)',packet_log):
    stream,kind,pts,pts_time,dts,dts_time,duration,duration_time=m.groups()
    packets[kind].append({'packet':len(packets[kind]),'stream':int(stream),'pts':int(pts),'dts':int(dts),'duration':int(duration)})
write('demux-packets.json',dict(packets))

frames=[]
vlog=(OUT/'video-decode.log').read_text(encoding='utf8',errors='replace')
for line in vlog.splitlines():
    m=re.search(r'Parsed_showinfo.* n:\s*(\d+) pts:\s*(-?\d+) pts_time:([^ ]+).* iskey:(\d+) type:(\w+) checksum:([0-9A-F]+)',line)
    if m:
        n,pts,t,key,kind,checksum=m.groups()
        frames.append({'frame':int(n),'pts':int(pts),'pts_time_s':float(t),'keyframe':bool(int(key)),'frame_type':kind,'decoded_yuv_checksum':checksum})
audio=[]
alog=(OUT/'audio-decode.log').read_text(encoding='utf8',errors='replace')
for line in alog.splitlines():
    m=re.search(r'Parsed_ashowinfo.* n:(\d+) pts:(-?\d+) pts_time:([^ ]+).* rate:(\d+) nb_samples:(\d+) checksum:([0-9A-F]+)',line)
    if m:
        n,pts,t,rate,ns,checksum=m.groups()
        audio.append({'frame':int(n),'pts':int(pts),'pts_time_s':float(t),'sample_rate':int(rate),'samples':int(ns),'decoded_audio_checksum':checksum})
write('decoded-video-frames.json',frames)
write('decoded-audio-frames.json',audio)

summary={'container':[],'demux_counts':{k:len(v) for k,v in packets.items()},'decoded_counts':{'video':len(frames),'audio':len(audio)}}
for tr in tracks:
    kind={'vide':'video','soun':'audio'}[tr['handler']]
    ps=packets[kind];ss=tr['samples']
    delta_pts=[p['pts']-s['pts'] for p,s in zip(ps,ss)]
    delta_dts=[p['dts']-s['dts'] for p,s in zip(ps,ss)]
    assert len(ps)==len(ss)
    summary['container'].append({'kind':kind,'timescale':tr['timescale'],'edits':tr['edits'],'stts':tr['stts'],'demux_minus_container_pts_counts':dict(Counter(delta_pts)),'demux_minus_container_dts_counts':dict(Counter(delta_dts)),'duplicate_sample_payloads':[{ 'sha256':h,'samples':[s['sample'] for s in ss if s['sha256']==h]} for h,n in Counter(s['sha256'] for s in ss).items() if n>1]})
summary['video_decoded_non_40ms_steps']=[{'before':a,'after':b,'delta_pts':b['pts']-a['pts']} for a,b in zip(frames,frames[1:]) if b['pts']-a['pts']!=3600]
summary['audio_decoded_noncontiguous_steps']=[{'before':a,'after':b,'gap_samples':b['pts']-a['pts']-a['samples']} for a,b in zip(audio,audio[1:]) if b['pts'] != a['pts']+a['samples']]
summary['video_pts_demux_decoded_multisets_equal']=Counter(p['pts'] for p in packets['video'])==Counter(f['pts'] for f in frames)
summary['audio_pts_demux_decoded_equal']=[p['pts'] for p in packets['audio']]==[f['pts'] for f in audio]
summary['video_keyframes']=[f for f in frames if f['keyframe']]
write('clock-comparison.json',summary)
print(json.dumps(summary,indent=2))
