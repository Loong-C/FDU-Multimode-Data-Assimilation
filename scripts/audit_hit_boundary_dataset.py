"""Actually re-encode old/new training datasets and verify the unchanged prefix.

Reads only the five BFMD training matches and fifteen already-opened raw training
clips. No training, validation, test, legacy BFMD, or v3 inference is performed.
"""
import gc
import hashlib
import inspect
import json
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from badminton import hit_rally_model as rhm
from scripts import train_hit_raw_adaptation as adaptation, train_hit_rally as training
from scripts.hit_exposed_training import load_exposed_raw_training

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/work/hit_left_boundary_training'
LEGACY_SHA='d96b76ac5520a9592713801e26a5b6b01ef08dd4270f2790cfc5772974f7bb11'


def digest_bytes(value):return hashlib.sha256(value).hexdigest()
def dataset_hashes(data):
    rows=[]
    for x,y in data:
        hx=digest_bytes(str(tuple(x.shape)).encode()+x.numpy().tobytes())
        hy=digest_bytes(str(tuple(y.shape)).encode()+y.numpy().tobytes())
        rows.append({'frames':len(x),'x_sha256':hx,'y_sha256':hy})
    return rows,digest_bytes(json.dumps(rows,separators=(',',':')).encode())


def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    source=(ROOT/'results/hit_detection/left-boundary-training-audit/build-dataset-before-boundary.txt').read_bytes()
    assert digest_bytes(source)==LEGACY_SHA
    namespace=dict(vars(adaptation));exec(source.decode('utf8'),namespace);legacy=namespace['build_dataset']
    encoder_sha=digest_bytes(inspect.getsource(adaptation.encode_record).encode())
    model_path=ROOT/'results/hit_detection/rally_hit_raw.npz'
    teacher=rhm.load_model(model_path,device='cpu')
    original_raw,provenance=adaptation.load_raw_training()
    exposed,exposed_provenance=load_exposed_raw_training()
    raw=original_raw+exposed
    # Opened camera-cut clips can yield multiple independent source segments.
    assert len(original_raw)==18 and len(exposed_provenance['clips'])==6
    assert len({r['match'] for r in raw})==15
    window=float(teacher.get('pre_serve_window_s',.5))
    bfmd=[training.pad_missing_context(r,before_s=window+.25) for r in training.iter_rich_rallies('train')]
    assert len(bfmd)==461 and len({r['match'] for r in bfmd})==5
    opts=dict(camera_views=1,camera_target_policy='visible-events-v2')
    started=time.monotonic()
    print('Actual legacy encoding: 5 BFMD train matches + 15 already-opened raw clips, no Fuzhou overlay.',flush=True)
    with threadpool_limits(limits=2):
        old,old_counts,old_conversion=legacy(bfmd,raw,teacher,4,**opts)
        old_rows,old_hash=dataset_hashes(old);old_length=len(old)
        print('Legacy encoded',old_length,'sequences',round(time.monotonic()-started,2),'s',flush=True)
        del old;gc.collect()
        audits=[]
        new,new_counts,new_conversion=adaptation.build_dataset(bfmd,raw,teacher,4,**opts,boundary_negative_views=1,boundary_audit=audits)
        new_prefix_rows,new_hash=dataset_hashes(new[:old_length])
        extra_rows,extra_hash=dataset_hashes(new[old_length:])
    assert old_rows==new_prefix_rows and old_hash==new_hash
    assert old_conversion==new_conversion
    assert all(new_counts[k]==v for k,v in old_counts.items())
    assert len(audits)==461 and sum(r['accepted'] for r in audits)==451
    assert len(extra_rows)==451 and new_counts['boundary_negative_sequences']==451
    assert all(r['encoded_sequences']==int(r['accepted']) for r in audits)
    assert digest_bytes(inspect.getsource(adaptation.encode_record).encode())==encoder_sha
    report=dict(scope='Five original BFMD train matches + fifteen previously opened raw training clips; no validation/test/legacy BFMD/v3 or Fuzhou reviewed overlay.',
        comparison='Both legacy and enabled paths actually re-encoded every original BFMD/raw record, including CPU teacher auxiliary predictions; no feature-cache reuse.',
        teacher_sha256=digest_bytes(model_path.read_bytes()),legacy_build_dataset_sha256=LEGACY_SHA,unchanged_encode_record_sha256=encoder_sha,
        current_training_script_sha256=digest_bytes((ROOT/'scripts/train_hit_raw_adaptation.py').read_bytes()),
        helper_sha256=digest_bytes((ROOT/'scripts/hit_boundary_training.py').read_bytes()),
        old_counts=old_counts,new_counts=new_counts,old_sequences=old_length,new_sequences=len(new),appended_sequences=len(extra_rows),
        exact_old_prefix_x_and_y_equal=True,raw_visual_departure_conversions_equal=True,original_counts_meanings_preserved=True,
        old_prefix_sha256=old_hash,new_prefix_sha256=new_hash,appended_sequence_sha256=extra_hash,
        all_source_audits=audits,source_split='train only',bfmd_matches=sorted({r['match'] for r in bfmd}),
        raw_record_count=len(raw),raw_training_source_ids=[r['id'] for r in raw],raw_source_provenance=provenance,opened_source_provenance=exposed_provenance,
        old_prefix_sequences=old_rows,appended_sequence_hashes=extra_rows,elapsed_s=time.monotonic()-started)
    (OUT/'dataset-prefix-audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8',newline='\n')
    print('PASS: original prefix',old_length,'exact X/Y and conversions preserved; appended451; hash',old_hash,flush=True)


if __name__=='__main__':main()
