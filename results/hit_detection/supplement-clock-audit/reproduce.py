"""Repeat clock diagnostics into a separate data/work output, preserving this archive."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import imageio_ffmpeg

ARCHIVE=Path(__file__).resolve().parent
ROOT=ARCHIVE.parents[2]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,default=ROOT/'data/work/hit_supplement_clock_reproduction')
args=parser.parse_args()
OUT=(args.output if args.output.is_absolute() else ROOT/args.output).resolve()
if OUT==ARCHIVE.resolve():
    parser.error('--output must not be the archived audit directory')
# The two standalone parsers intentionally derive ROOT from their directory.
# Keep their copied scripts at the original three-level depth under this repo.
if OUT.parent!=(ROOT/'data/work').resolve():
    parser.error('--output must be a direct child directory of this repository data/work')
archive_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ARCHIVE.iterdir() if p.is_file()}
OUT.mkdir(parents=True,exist_ok=True)
for name in ('inspect_clock.py','assess_admissibility.py','commands.json','decoder-thread-check.json'):
    shutil.copyfile(ARCHIVE/name,OUT/name)
source=ROOT/'data/raw/hit-detection-supplement/am_singles/match_china2/rally_video/singles0.mp4'
expected='a11607c48d8bc85a2229527b6f34036c007dd016c653d874cd178c9da954e718'
assert hashlib.sha256(source.read_bytes()).hexdigest()==expected
commands=json.loads((OUT/'commands.json').read_text(encoding='utf8'))
for name,spec in commands.items():
    command=[imageio_ffmpeg.get_ffmpeg_exe(),*spec['command'][1:]]
    result=subprocess.run(command,cwd=ROOT,capture_output=True,check=True)
    (OUT/(name+'.log')).write_bytes(result.stderr)
    spec.update(command=command,returncode=result.returncode,log_bytes=len(result.stderr),sha256=hashlib.sha256(result.stderr).hexdigest())
(OUT/'commands.json').write_text(json.dumps(commands,indent=2)+'\n',encoding='utf8',newline='\n')
subprocess.run([sys.executable,str(OUT/'inspect_clock.py')],cwd=ROOT,check=True)
single=json.loads((OUT/'decoder-thread-check.json').read_text(encoding='utf8'))
command=[imageio_ffmpeg.get_ffmpeg_exe(),*single['command'][1:]]
result=subprocess.run(command,cwd=ROOT,capture_output=True,check=True)
(OUT/'video-single-thread.log').write_bytes(result.stderr)
rows=[]
for line in result.stderr.decode('utf8',errors='replace').splitlines():
    m=re.search(r'Parsed_showinfo.* n:\s*(\d+) pts:\s*(-?\d+).* checksum:([0-9A-F]+)',line)
    if m:rows.append((int(m[1]),int(m[2]),m[3]))
frames=json.loads((OUT/'decoded-video-frames.json').read_text(encoding='utf8'))
assert rows==[(f['frame'],f['pts'],f['decoded_yuv_checksum']) for f in frames]
single.update(command=command,returncode=0,decoded_frames=len(rows),all_frame_pts_pixel_checksums_equal=True)
(OUT/'decoder-thread-check.json').write_text(json.dumps(single,indent=2)+'\n',encoding='utf8',newline='\n')
subprocess.run([sys.executable,str(OUT/'assess_admissibility.py')],cwd=ROOT,check=True)
assert hashlib.sha256(source.read_bytes()).hexdigest()==expected
core=['container-sample-tables.json','demux-packets.json','decoded-video-frames.json',
      'decoded-audio-frames.json','clock-comparison.json','decoder-thread-check.json',
      'candidate-segments-source-mapping.json','admissibility.json']
checks=[]
for name in core:
    archived=json.loads((ARCHIVE/name).read_text(encoding='utf8'))
    reproduced=json.loads((OUT/name).read_text(encoding='utf8'))
    if name=='admissibility.json':
        archived.pop('created_utc',None);reproduced.pop('created_utc',None)
    equal=archived==reproduced
    checks.append({'path':name,'content_equal_except_declared_run_timestamp':equal,
                   'archived_sha256':archive_hashes[name],
                   'reproduced_sha256':hashlib.sha256((OUT/name).read_bytes()).hexdigest()})
    assert equal,name
assert archive_hashes=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ARCHIVE.iterdir() if p.is_file()}
comparison={'archive_unchanged':True,'source_unchanged':True,'output':str(OUT),
            'comparison_exclusion':'Only admissibility.json created_utc; logs can contain process addresses and timing.',
            'core_checks':checks}
(OUT/'reproduction-comparison.json').write_text(json.dumps(comparison,indent=2)+'\n',encoding='utf8',newline='\n')
manifest=json.loads((OUT/'integrity.json').read_text(encoding='utf8'))
cp=OUT/'reproduction-comparison.json'
manifest['artifacts']=[item for item in manifest['artifacts'] if item['path']!=cp.name]
manifest['artifacts'].append({'path':cp.name,'bytes':cp.stat().st_size,'sha256':hashlib.sha256(cp.read_bytes()).hexdigest()})
(OUT/'integrity.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8',newline='\n')
print('Reproduction passed; source and archived measurements unchanged:',OUT)
