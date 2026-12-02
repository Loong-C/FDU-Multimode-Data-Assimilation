"""Read-only target audit: reconstruct camera-views=1 using only BFMD train."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from badminton import hit_rally_model as rhm
from scripts import train_hit_rally as training
from scripts import train_hit_raw_adaptation as adaptation
from scripts.train_hit_detector import SEED, perturb_track



import sys
HERE = Path(__file__).resolve().parent
REPLAY = Path('data/work/hit_camera_target_audit/replay')
REPLAY.mkdir(parents=True, exist_ok=True)
assert sha256(Path('results/hit_detection/rally_hit_raw.npz').read_bytes()).hexdigest() == '6c77beb994cc273145c2cbc872846a7e3fa5b29b6afa8c5c2cc2650181c4fed4'

import ast
import subprocess
from types import SimpleNamespace
LEGACY_REVISION = '42f244505b9ddb927c4e2aef62d62aae92ccb3b3'
legacy_source = subprocess.check_output(['git','show',LEGACY_REVISION + ':scripts/train_hit_raw_adaptation.py']).decode('utf-8').replace('\r\n','\n').replace('\r','\n')
legacy_namespace = dict(vars(adaptation))
selected = [node for node in ast.parse(legacy_source).body if isinstance(node, ast.FunctionDef) and node.name in ('encode_record','random_camera_views')]
assert len(selected) == 2
exec(compile(ast.Module(body=selected,type_ignores=[]), '<pinned 42f target functions>', 'exec'), legacy_namespace)
adaptation = SimpleNamespace(**{name:legacy_namespace[name] for name in ('encode_record','random_camera_views')})
def frozen_lf_hash(name):
    content = legacy_source if name == 'scripts/train_hit_raw_adaptation.py' else Path(name).read_text(encoding='utf-8')
    return sha256(content.encode()).hexdigest()
for dependency in ('scripts/hit_training_data.py','scripts/train_hit_detector.py','configs/hit-events/bfmd.json'):
    pinned = subprocess.check_output(['git','show',LEGACY_REVISION + ':' + dependency]).decode('utf-8').replace('\r\n','\n').replace('\r','\n')
    assert sha256(pinned.encode()).hexdigest() == sha256(Path(dependency).read_text().encode()).hexdigest(), dependency

OUT = REPLAY
invocation = json.loads((HERE/'source-context-v1-invocation.json').read_text())
sources = {name: frozen_lf_hash(name)
           for name in invocation['source_lf_sha256'] if name != 'badminton/hit_multimodal.py'}
assert all(value == invocation['source_lf_sha256'][name] for name, value in sources.items())
if '--verify-source-only' in sys.argv:
    print('Pinned source-context-v1 source and model identities verified; no BFMD data opened.')
    raise SystemExit(0)
teacher = rhm.load_model('results/hit_detection/rally_hit_raw.npz', device='cpu')
torch.set_num_threads(2)
records = [training.pad_missing_context(row, before_s=teacher['pre_serve_window_s'] + .25)
           for row in training.iter_rich_rallies('train')]
stress = np.random.default_rng(SEED)
raw_rng1, raw_rng2 = np.random.default_rng(SEED + 101), np.random.default_rng(SEED + 202)
camera_rng = np.random.default_rng(SEED + 303)
stats = Counter(source_rallies=len(records))
per_variant, per_match = {}, {}
boundary_rows, crop_rows = [], []
eps = 1e-9


def inside(events, start, stop):
    return (events >= start - eps) & (events < stop - eps)


def nearest_outside(clock, events, retained):
    if not len(events):
        return np.zeros(len(clock), dtype=bool), np.full(len(clock), -1, dtype=int)
    indices = abs(clock[:, None] - events).argmin(axis=1)
    return ~retained[indices], indices


def visible_event_targets(clock, hits, bounces, hit_in, bounce_in):
    result = training.build_sequence_targets(clock, hits[hit_in], bounces[bounce_in])
    original = training.build_sequence_targets(clock, hits, bounces)
    result[:, 1] = original[:, 1] if len(hits) and hit_in[0] else 0
    result[:, 3] = original[:, 3]
    return result


for ri, record in enumerate(records):
    variants = [('native', record), ('stress', dict(record, xy_px=perturb_track(record, stress))),
                ('raw1', training.augment_raw_domain(record, raw_rng1)),
                ('raw2', training.augment_raw_domain(record, raw_rng2))]
    for variant_name, variant in variants:
        stats['variants'] += 1
        stats['uncropped_encoded_sequences'] += sum(1 for _ in rhm.macro_runs(
            variant['times_s'], variant['xy_px'], variant['image_size'], pre_serve_window_s=teacher['pre_serve_window_s']))
        for view in adaptation.random_camera_views(variant, camera_rng, 1):
            vc = per_variant.setdefault(variant_name, Counter())
            mc = per_match.setdefault(record['match'], Counter())
            local = Counter(crops=1)
            t = view['times_s']; hits = view['hits_s']; bounces = view['bounces_s']
            start_index = int(np.searchsorted(variant['times_s'], t[0]))
            stop_index = start_index + len(t)
            stop_t = float(variant['times_s'][stop_index]) if stop_index < len(variant['times_s']) else float(
                t[-1] + np.median(np.diff(t)))
            np.testing.assert_array_equal(t, variant['times_s'][start_index:stop_index])
            np.testing.assert_array_equal(hits, variant['hits_s'])
            np.testing.assert_array_equal(bounces, variant['bounces_s'])
            hit_in = inside(hits, t[0], stop_t)
            bounce_in = inside(bounces, t[0], stop_t)
            closed_in = (hits >= t[0] - eps) & (hits <= t[-1] + eps)
            local['left_cut_crops'] = int(start_index > 0)
            local['right_cut_crops'] = int(stop_index < len(variant['times_s']))
            local['no_inside_hit_crops'] = int(not hit_in.any())
            local['no_inside_hit_point_span_crops'] = int(not closed_in.any())
            local['serve_outside_crops'] = int(len(hits) and not hit_in[0])
            local['first_retained_hit_is_not_serve_crops'] = int(hit_in.any() and not hit_in[0])
            targets = training.build_sequence_targets(t, hits, bounces)
            outside, nearest = nearest_outside(t, hits, hit_in)
            outside_point, _ = nearest_outside(t, hits, closed_in)
            crop_bad = []
            for edge, index in (('first', 0), ('last', len(t) - 1)):
                local[f'crop_{edge}_boundary_checks'] += 1
                if targets[index, 0] >= .45:
                    local[f'crop_{edge}_hit_ge_045'] += 1
                    if outside[index]:
                        local[f'crop_{edge}_positive_from_outside'] += 1
                        crop_bad.append(index)
                    if outside_point[index]:
                        local[f'crop_{edge}_positive_from_outside_point_span'] += 1
                if targets[index, 0] >= .45 and not hit_in.any():
                    local[f'crop_{edge}_positive_no_inside_reference'] += 1
            local['crops_with_positive_outside_boundary'] = int(bool(crop_bad))
            local['no_inside_hit_crops_with_positive_boundary'] = int(bool(crop_bad) and not hit_in.any())
            sequences = list(rhm.macro_runs(t, view['xy_px'], view['image_size'],
                                          pre_serve_window_s=teacher['pre_serve_window_s']))
            local['encoded_sequences'] = len(sequences)
            local['crops_without_encoded_sequences'] = int(not sequences)
            actual_bad, frame_bad, off_bad = False, False, False
            for seq_index, (indices, clock, features, _) in enumerate(sequences):
                y = training.build_sequence_targets(clock, hits, bounces)
                proposed = visible_event_targets(clock, hits, bounces, hit_in, bounce_in)
                external, near = nearest_outside(clock, hits, hit_in)
                external_point_span, _ = nearest_outside(clock, hits, closed_in)
                bexternal, _ = nearest_outside(clock, bounces, bounce_in)
                local['encoded_frames'] += len(clock)
                high = (y[:, 0] >= .45) & external
                weighted_offset = (y[:, 5] > 0) & external
                local['encoded_hit_positive_from_outside_frames'] += int(high.sum())
                local['encoded_offset_supervised_toward_outside_frames'] += int(weighted_offset.sum())
                local['encoded_bounce_positive_from_outside_frames'] += int(((y[:, 2] >= .45) & bexternal).sum())
                local['encoded_serve_positive_with_serve_outside_frames'] += int(((y[:, 1] >= .45) & bool(len(hits) and not hit_in[0])).sum())
                local['encoded_no_inside_reference_hit_positive_frames'] += int(high.sum()) if not hit_in.any() else 0
                local['encoded_no_inside_reference_live_frames'] += int((y[:, 3] > 0).sum()) if not hit_in.any() else 0
                frame_bad |= bool(high.any()); off_bad |= bool(weighted_offset.any())
                naive = training.build_sequence_targets(clock, hits[hit_in], bounces[bounce_in])
                local['naive_trim_changes_serve_frames'] += int((abs(naive[:, 1] - proposed[:, 1]) > 1e-7).sum())
                local['naive_trim_changes_live_frames'] += int((naive[:, 3] != y[:, 3]).sum())
                assert np.array_equal(proposed[:, 3], y[:, 3])
                for col, key in enumerate(('hit', 'serve', 'bounce', 'live', 'offset', 'offset_weight')):
                    local[f'visible_events_changes_{key}_frames'] += int((abs(proposed[:, col] - y[:, col]) > 1e-7).sum())
                for edge, index in (('first', 0), ('last', len(clock) - 1)):
                    local[f'encoded_{edge}_boundary_checks'] += 1
                    if y[index, 0] >= .45:
                        local[f'encoded_{edge}_hit_ge_045'] += 1
                        if external_point_span[index]:
                            local[f'encoded_{edge}_positive_from_outside_point_span'] += 1
                    if high[index]:
                        actual_bad = True
                        local[f'encoded_{edge}_positive_from_outside'] += 1
                        local[f'encoded_{edge}_positive_no_inside_reference'] += int(not hit_in.any())
                        boundary_rows.append(dict(id=record['id'], variant=variant_name, macro=seq_index,
                            edge=edge, crop_indices=[start_index, stop_index], crop_times_half_open=[float(t[0]), stop_t],
                            inside_hit_count=int(hit_in.sum()), frame_time=float(clock[index]),
                            label_time=float(hits[near[index]]), label_distance_s=float(hits[near[index]] - clock[index]),
                            y_hit=float(y[index, 0]), y_serve=float(y[index, 1]), y_live=float(y[index, 3]),
                            y_offset=float(y[index, 4]), offset_weight=float(y[index, 5]),
                            proposed_hit=float(proposed[index, 0])))
            local['crops_with_encoded_outside_boundary_positive'] = int(actual_bad)
            local['crops_with_encoded_outside_positive'] = int(frame_bad)
            local['crops_with_outside_offset_supervision'] = int(off_bad)
            # Verify the actual encoder output, not only the target helper, on all
            # affected crops and a deterministic unaffected sample.
            if actual_bad or (ri % 53 == 0 and variant_name == 'native'):
                encoded, _ = adaptation.encode_record(view, teacher)
                assert len(encoded) == len(sequences)
                for (_, actual_y), (_, clock, _, _) in zip(encoded, sequences):
                    np.testing.assert_array_equal(actual_y.numpy()[:, :6], training.build_sequence_targets(clock, hits, bounces))
                    assert (actual_y.numpy()[:, 6] == 1).all()
                local['actual_encoder_crops_verified'] += 1
            stats.update(local); vc.update(local); mc.update(local)
            crop_rows.append(dict(id=record['id'], variant=variant_name, start=start_index, stop=stop_index,
                                  first_time=float(t[0]), stop_time=stop_t, inside_hits=int(hit_in.sum()), **local))
    if (ri + 1) % 100 == 0:
        print('audited', ri + 1, 'train rallies', flush=True)

expected = json.loads((HERE/'source-context-v1-dataset.json').read_text())['dataset']
assert stats['encoded_sequences'] == expected['camera_cut_sequences']
assert stats['uncropped_encoded_sequences'] + stats['encoded_sequences'] == expected['bfmd_sequences']
assert all(frozen_lf_hash(name) == value for name, value in sources.items())
report = dict(protocol=__doc__, source_lf_sha256=sources, source_revision=invocation['start_revision'],
              seeds=dict(stress=SEED, raw1=SEED+101, raw2=SEED+202, camera=SEED+303),
              target_threshold=.45, gaussian_hit_sigma_s=.028,
              hit_threshold_distance_s=float(.028 * np.sqrt(-2 * np.log(.45))),
              definition='Primary crop membership is half-open [first retained timestamp, first excluded timestamp). Also report closed retained-point-span sensitivity. Outside-positive means the nearest hit creating y_hit >= .45 lies outside this camera crop; another contact may exist elsewhere inside the crop. A separate zero-inside-reference count distinguishes that stricter case.',
              clock='Camera slices retain the exact augmented-record timestamps and unmodified original hit/bounce arrays. BFMD rich rallies themselves use rally-relative clocks, and padding/augmentation may shift or resample those clocks before camera cropping; this audit does not call them absolute publisher-match clocks.',
              policy_proposal='Future opt-in visible-events target policy: hit/bounce/offset only use references inside the camera crop, serve keeps the original first-contact identity and is zero if that original serve is outside, live retains original whole-rally bounds. Do not change current v1 default or old reports.',
              raw_splits_read=['train'], no_validation_test_legacy_tracks_or_labels_read=True,
              artifacts_read_for_provenance=['data/work/hit_camera_adaptation/invocation.json',
                  'results/hit_detection/rally_hit_camera.validation.json (dataset counts only)'],
              outside_positive_target_quantiles={str(q):float(np.quantile([x['y_hit'] for x in boundary_rows],q))
                                                 for q in (0,.25,.5,.75,1)},
              stats=dict(stats), per_variant=per_variant, per_match=per_match,
              outside_boundary_examples=boundary_rows, crop_details=crop_rows)
OUT.mkdir(parents=True, exist_ok=True)
(OUT/'audit.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
print(json.dumps(dict(stats), indent=2), flush=True)
