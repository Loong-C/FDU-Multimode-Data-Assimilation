"""Train-only verification of opt-in visible-events targets after implementation."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from badminton import hit_rally_model as rhm
from scripts import train_hit_rally as training, train_hit_raw_adaptation as adaptation
from scripts.train_hit_detector import SEED, perturb_track



import sys
HERE = Path(__file__).resolve().parent
REPLAY = Path('data/work/hit_camera_target_audit/replay')
REPLAY.mkdir(parents=True, exist_ok=True)
assert sha256(Path('results/hit_detection/rally_hit_raw.npz').read_bytes()).hexdigest() == '6c77beb994cc273145c2cbc872846a7e3fa5b29b6afa8c5c2cc2650181c4fed4'

source = Path(adaptation.__file__)
source_hash = sha256(source.read_text().encode()).hexdigest()
expected = json.loads((HERE/'visible-events-v2-verification.json').read_text())['source_lf_sha256']
assert source_hash == expected, 'Use the pinned e49bd49 target implementation'
if '--verify-source-only' in sys.argv:
    print('Pinned visible-events-v2 source and model identities verified; no BFMD data opened.')
    raise SystemExit(0)
teacher = rhm.load_model('results/hit_detection/rally_hit_raw.npz', device='cpu')
records = [training.pad_missing_context(r, before_s=teacher['pre_serve_window_s'] + .25)
           for r in training.iter_rich_rallies('train')]
stress = np.random.default_rng(SEED)
raw1, raw2 = np.random.default_rng(SEED + 101), np.random.default_rng(SEED + 202)
camera1, camera2 = np.random.default_rng(SEED + 303), np.random.default_rng(SEED + 303)
old_digest, v1_digest, v2_digest = sha256(), sha256(), sha256()
stats = Counter()
examples = []
for ri, record in enumerate(records):
    variants = [('native', record), ('stress', dict(record, xy_px=perturb_track(record, stress))),
                ('raw1', training.augment_raw_domain(record, raw1)),
                ('raw2', training.augment_raw_domain(record, raw2))]
    for name, variant in variants:
        default_views = adaptation.random_camera_views(variant, camera1, 1)
        visible_views = adaptation.random_camera_views(variant, camera2, 1, target_policy='visible-events-v2')
        assert camera1.bit_generator.state == camera2.bit_generator.state
        for a, b in zip(default_views, visible_views):
            for key in ('times_s', 'xy_px', 'hits_s', 'bounces_s'):
                np.testing.assert_array_equal(a[key], b[key])
            assert 'camera_target_policy' not in a
            assert b['camera_target_policy'] == 'visible-events-v2'
        for is_camera, view in [(False, variant), *[(True, v) for v in default_views]]:
            for _, clock, _, _ in rhm.macro_runs(view['times_s'], view['xy_px'], view['image_size'],
                                                pre_serve_window_s=teacher['pre_serve_window_s']):
                hits, bounces = view['hits_s'], view['bounces_s']
                old = training.build_sequence_targets(clock, hits, bounces)
                v1 = adaptation.camera_sequence_targets(clock, hits, bounces)
                np.testing.assert_array_equal(old, v1)
                old_digest.update(old.tobytes()); v1_digest.update(v1.tobytes())
                stats['default_v1_sequences_exactly_equal'] += 1
                if not is_camera:
                    continue
                stats['camera_sequences'] += 1
                stats['camera_frames'] += len(clock)
                v2 = adaptation.camera_sequence_targets(clock, hits, bounces, 'visible-events-v2')
                v2_digest.update(v2.tobytes())
                np.testing.assert_array_equal(v2[:, 3], v1[:, 3])
                for index, label in enumerate(('hit', 'serve', 'bounce', 'live', 'offset', 'offset_weight')):
                    stats[f'changed_{label}_frames'] += int((abs(v2[:, index] - v1[:, index]) > 1e-7).sum())
                inside = (hits >= clock[0] - 1e-9) & (hits <= clock[-1] + 1e-9)
                if not inside.any():
                    stats['no_visible_reference_sequences'] += 1
                    assert (v2[:, [0, 1, 4, 5]] == 0).all()
                if len(hits) and not inside[0]:
                    assert (v2[:, 1] == 0).all()
                if not len(hits):
                    continue
                nearest = abs(clock[:, None] - hits).argmin(axis=1)
                outside = ~inside[nearest]
                bad = (v1[:, 0] >= .45) & outside
                offset_bad = (v1[:, 5] > 0) & outside
                stats['v1_strong_hit_targets_from_outside_encoded_clock'] += int(bad.sum())
                stats['v1_offset_weighted_toward_outside_encoded_clock'] += int(offset_bad.sum())
                stats['outside_offset_weights_removed_in_v2'] += int((offset_bad & (v2[:, 5] == 0)).sum())
                if bad.any():
                    stats['camera_sequences_with_strong_outside_targets'] += 1
                    stats['no_visible_reference_sequences_with_strong_outside_targets'] += int(not inside.any())
                for side, index in (('first', 0), ('last', len(clock) - 1)):
                    if bad[index]:
                        stats[f'v1_{side}_strong_outside_boundary'] += 1
                        stats['v2_strong_targets_remaining_at_old_outside_boundaries'] += int(v2[index, 0] >= .45)
                        examples.append(dict(id=record['id'], variant=name, edge=side,
                                             encoded_clock=[float(clock[0]), float(clock[-1])],
                                             source_label=float(hits[nearest[index]]),
                                             old_hit=float(v1[index, 0]), new_hit=float(v2[index, 0]),
                                             visible_hits=int(inside.sum())))
    if (ri + 1) % 100 == 0:
        print('verified', ri + 1, 'train rallies', flush=True)
assert stats['default_v1_sequences_exactly_equal'] == 3653
assert stats['camera_sequences'] == 1802
assert old_digest.hexdigest() == v1_digest.hexdigest()
assert sha256(source.read_text().encode()).hexdigest() == source_hash
result = dict(raw_splits_read=['train'], source_lf_sha256=source_hash,
              encoded_window='Closed actual macro-run clock [first sample,last sample], including actual 25 fps resampling endpoints; 1 ns numerical tolerance.',
              stats=dict(stats), original_v1_targets_sha256=old_digest.hexdigest(),
              default_v1_targets_sha256=v1_digest.hexdigest(), camera_v2_targets_sha256=v2_digest.hexdigest(),
              original_r1_audit='audit.json retained unchanged; its primary counts used half-open crop scope. This verification uses implemented per-encoded-clock closed scope.',
              examples=examples)
(REPLAY/'visible-events-v2-verification.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
print(json.dumps(result['stats'], indent=2), flush=True)
