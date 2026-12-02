"""Verify actual encoded X, valid, and live bytes for all BFMD train camera views."""
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from badminton import hit_rally_model as rhm
from scripts import train_hit_rally as training, train_hit_raw_adaptation as adaptation
from scripts.train_hit_detector import SEED, perturb_track


import sys
HERE = Path(__file__).resolve().parent
REPLAY = Path('data/work/hit_camera_target_audit/replay')
REPLAY.mkdir(parents=True, exist_ok=True)
assert sha256(Path('results/hit_detection/rally_hit_raw.npz').read_bytes()).hexdigest() == '6c77beb994cc273145c2cbc872846a7e3fa5b29b6afa8c5c2cc2650181c4fed4'

expected_sources = json.loads((HERE/'input-valid-live-parity.json').read_text())['source_lf_sha256']
assert all(sha256(Path(name).read_text().encode()).hexdigest() == value for name,value in expected_sources.items())
if '--verify-source-only' in sys.argv:
    print('Pinned encoder source and model identities verified; no BFMD data opened.')
    raise SystemExit(0)
torch.set_num_threads(2)
teacher = rhm.load_model('results/hit_detection/rally_hit_raw.npz', device='cpu')
sources = {name: sha256(Path(name).read_text().encode()).hexdigest() for name in (
    'scripts/train_hit_raw_adaptation.py', 'scripts/train_hit_rally.py',
    'badminton/hit_rally_model.py', 'badminton/hit_kinematics.py')}
records = [training.pad_missing_context(r, before_s=teacher['pre_serve_window_s'] + .25)
           for r in training.iter_rich_rallies('train')]
stress = np.random.default_rng(SEED)
raw1, raw2 = np.random.default_rng(SEED + 101), np.random.default_rng(SEED + 202)
camera1, camera2 = np.random.default_rng(SEED + 303), np.random.default_rng(SEED + 303)
digests = {policy: {key:sha256() for key in ('X', 'valid', 'live')}
           for policy in ('source-context-v1', 'visible-events-v2')}
sequence_count = frame_count = crop_count = 0
for ri, record in enumerate(records):
    variants = [record, dict(record, xy_px=perturb_track(record, stress)),
                training.augment_raw_domain(record, raw1), training.augment_raw_domain(record, raw2)]
    for variant in variants:
        old = adaptation.random_camera_views(variant, camera1, 1)
        new = adaptation.random_camera_views(variant, camera2, 1, target_policy='visible-events-v2')
        assert camera1.bit_generator.state == camera2.bit_generator.state
        for v1, v2 in zip(old, new):
            crop_count += 1
            before = {key:sha256(v1[key].tobytes()).hexdigest() for key in ('times_s', 'xy_px', 'hits_s', 'bounces_s')}
            assert before == {key:sha256(v2[key].tobytes()).hexdigest() for key in before}
            # Kinematics is evaluated once on the real source slice; the same
            # immutable macro tuples are fed to both actual encoder branches.
            runs = list(rhm.macro_runs(v1['times_s'], v1['xy_px'], v1['image_size'],
                                      pre_serve_window_s=teacher['pre_serve_window_s']))
            with patch.object(rhm, 'macro_runs', return_value=runs):
                encoded1, _ = adaptation.encode_record(v1, teacher)
                encoded2, _ = adaptation.encode_record(v2, teacher)
            assert len(encoded1) == len(encoded2)
            for (x1, y1), (x2, y2) in zip(encoded1, encoded2):
                first = dict(X=x1.numpy(), valid=y1.numpy()[:, 6], live=y1.numpy()[:, 3])
                second = dict(X=x2.numpy(), valid=y2.numpy()[:, 6], live=y2.numpy()[:, 3])
                for key in first:
                    assert first[key].shape == second[key].shape
                    assert first[key].tobytes() == second[key].tobytes(), key
                    digests['source-context-v1'][key].update(first[key].tobytes())
                    digests['visible-events-v2'][key].update(second[key].tobytes())
                sequence_count += 1; frame_count += len(y1)
            for view in (v1, v2):
                assert before == {key:sha256(view[key].tobytes()).hexdigest() for key in before}
    if (ri + 1) % 100 == 0:
        print('input parity', ri + 1, 'train rallies', flush=True)
hashes = {policy:{key:checksum.hexdigest() for key, checksum in fields.items()} for policy, fields in digests.items()}
assert hashes['source-context-v1'] == hashes['visible-events-v2']
assert (crop_count, sequence_count, frame_count) == (1844, 1802, 329366)
assert all(sha256(Path(name).read_text().encode()).hexdigest() == value for name,value in sources.items())
report = dict(raw_splits_read=['train'], source_lf_sha256=sources, source_rallies=len(records),
              camera_crops=crop_count, encoded_sequences=sequence_count, encoded_frames=frame_count,
              actual_encode_record_called_for_both_policies=True,
              kinematics='One real macro_runs computation per camera slice, shared immutable outputs supplied to both actual encoder branches to isolate target semantics.',
              source_clock_xy_hit_bounce_arrays_unchanged=True, random_crop_rng_states_identical=True,
              X_valid_live_bitwise_identical=True, concatenated_array_sha256=hashes)
(REPLAY/'input-valid-live-parity.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2),flush=True)
