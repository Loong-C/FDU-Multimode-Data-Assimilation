"""Post-hoc frozen-interval sensitivity of existing Fuzhou prediction caches.

No detector inference, threshold adjustment, reference mutation, or midpoint labels.
Run: python -m data.work.fuzhou_full_reference_review.score_model_sensitivity
"""
from collections import Counter
import csv
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from badminton.event_scores import match_times

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'results/hit_detection/fuzhou-reference-review'
FROZEN_PROPOSAL_SHA = '1dbc86cbca3ab62c62b687ae84f2c0e714a7fbf79a3d22ccadd6b4bd045c7af4'
MODELS = {
    'camera-visible': ('hit_camera_visible_events', 'results/hit_detection/camera-visible-development.json',
        '5c85407398218d1fac1653c54f880e223536548f284a5a41e1571e9821f6c3eb'),
    'promoted-temporal': ('hit_promoted_v2_adaptation', 'results/hit_detection/promoted-v2-training-clips.json',
        'ace5bb0b1832271e3ab4f3726fa1a03cd07d894cd3876fcc58245bc4a438b80e'),
    'promoted-frame': ('hit_promoted_frame_adaptation', 'data/work/hit_promoted_frame_adaptation/development.json',
        'e47cc193db24db4fe33c5e75f96bd01ba600ad3236e46dac8eead45e69ca8038'),
}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def distance_matrix(bounds, detected, mode):
    bounds = np.asarray(bounds, float).reshape(-1, 2)
    detected = np.asarray(detected, float)
    if mode == 'nearest':
        return np.maximum(np.maximum(bounds[:, 0, None] - detected, detected - bounds[:, 1, None]), 0)
    if mode == 'worst':
        return np.maximum(abs(bounds[:, 0, None] - detected), abs(bounds[:, 1, None] - detected))
    raise ValueError(mode)


def match_costs(cost, tolerance):
    """Ordered DP: maximize cardinality, then minimize total eligible distance."""
    n, m = cost.shape
    counts = np.zeros((n + 1, m + 1), int)
    totals = np.zeros((n + 1, m + 1))
    moves = np.zeros((n + 1, m + 1), np.int8)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = [(counts[i-1, j], -totals[i-1, j], 1),
                       (counts[i, j-1], -totals[i, j-1], 2)]
            delta = cost[i-1, j-1]
            if delta <= tolerance + 1e-12:
                options.append((1 + counts[i-1, j-1], -totals[i-1, j-1] - delta, 3))
            count, negative_total, move = max(options)
            counts[i, j], totals[i, j], moves[i, j] = count, -negative_total, move
    pairs = []
    i, j = n, m
    while i and j:
        move = moves[i, j]
        if move == 3:
            pairs.append((i-1, j-1))
        i -= int(move != 2)
        j -= int(move != 1)
    return pairs[::-1]


def verify_assignment(cost, tolerance, pairs):
    """Independent unconstrained bipartite assignment, including unmatched rows."""
    n, m = cost.shape
    # One dummy column per reference; penalty dominates every possible valid sum.
    penalty = 10 * (n + m + 1) * (tolerance + 1)
    expanded = np.full((n, m + n), penalty)
    expanded[:, :m] = np.where(cost <= tolerance + 1e-12, cost, penalty * (n + 1))
    rows, cols = linear_sum_assignment(expanded)
    oracle = [(int(i), int(j)) for i, j in zip(rows, cols) if j < m and cost[i, j] <= tolerance + 1e-12]
    assert len(oracle) == len(pairs)
    assert abs(sum(cost[i, j] for i, j in oracle) - sum(cost[i, j] for i, j in pairs)) < 1e-9


def self_test():
    rng = np.random.default_rng(20261202)
    for _ in range(200):
        n, m = rng.integers(1, 7, size=2)
        ref = np.sort(rng.uniform(0, 3, n))
        det = np.sort(rng.uniform(0, 3, m))
        tol = float(rng.uniform(.01, .4))
        point_cost = distance_matrix(np.column_stack([ref, ref]), det, 'nearest')
        assert match_costs(point_cost, tol) == match_times(ref, det, tol)
        # Ordered disjoint random intervals; brute force permits crossings and
        # tests cardinality/cost without sharing the order-preserving recurrence.
        edges = np.sort(rng.uniform(0, 3, n * 2)).reshape(n, 2)
        for mode in ('nearest', 'worst'):
            cost = distance_matrix(edges, det, mode)
            @lru_cache(None)
            def brute(i, used):
                if i == n:
                    return 0, 0.0
                options = [brute(i + 1, used)]
                for j in range(m):
                    if not used & (1 << j) and cost[i, j] <= tol + 1e-12:
                        count, negative_cost = brute(i + 1, used | (1 << j))
                        options.append((count + 1, negative_cost - cost[i, j]))
                return max(options)
            pairs = match_costs(cost, tol)
            oracle = brute(0, 0)
            assert len(pairs) == oracle[0]
            assert abs(sum(cost[i, j] for i, j in pairs) + oracle[1]) < 1e-9
            verify_assignment(cost, tol, pairs)
    # Closed endpoints, a greedy cardinality trap, empty predictions, and
    # 25fps three/four-frame brackets at 50ms.
    assert len(match_costs(np.array([[.10, .02], [.20, .08]]), .10)) == 2
    assert match_costs(np.zeros((2, 0)), .05) == []
    assert distance_matrix([[0, .08]], [.04], 'worst')[0, 0] <= .05
    assert distance_matrix([[0, .12]], [.06], 'worst')[0, 0] > .05
    return dict(random_point_cases=200, random_interval_bruteforce_cases=400,
                random_assignment_cases=400, boundary_cases_passed=True)


def counts(tp, n, m):
    return dict(reference_count=n, predicted_count=m, tp=tp, fp=m-tp, fn=n-tp,
                precision=tp/m if m else None, recall=tp/n if n else None,
                f1=2*tp/(n+m) if n+m else None)


def score(contacts, bounds, events, mode, tolerance):
    detected = [e['time_s'] for e in events]
    cost = distance_matrix(bounds, detected, mode)
    pairs = match_costs(cost, tolerance)
    verify_assignment(cost, tolerance, pairs)
    used_ref, used_det = {i for i, _ in pairs}, {j for _, j in pairs}
    result = counts(len(pairs), len(contacts), len(events))
    result.update(matches=[dict(shot_index=contacts[i]['shot_index'],
                                detected_frame=events[j]['frame'], detected_time_s=events[j]['time_s'],
                                reference_bounds_s=list(bounds[i]), distance_ms=float(cost[i, j]*1000),
                                signed_point_error_ms=float((detected[j]-bounds[i][0])*1000) if bounds[i][0] == bounds[i][1] else None)
                           for i, j in pairs],
                  missed_shot_indices=[c['shot_index'] for i, c in enumerate(contacts) if i not in used_ref],
                  extra_detected_frames=[e['frame'] for j, e in enumerate(events) if j not in used_det])
    return result


def main():
    tests = self_test()
    tracked = {}
    def load(path):
        path = Path(path)
        tracked[str(path.relative_to(ROOT)).replace('\\', '/')] = digest(path)
        return json.loads(path.read_text(encoding='utf-8'))
    proposal = load(ARCHIVE / 'proposal.json')
    assert digest(ARCHIVE / 'proposal.json') == FROZEN_PROPOSAL_SHA
    sources = load(ARCHIVE / 'sources.json')
    source_by_tag = {c['tag']: c for c in sources['clips']}
    clock = {}
    width_rows, representative_rows = [], []
    for clip in proposal['clips']:
        tag = clip['tag']
        path = ROOT / 'data/work/hit_cut_validation' / tag / 'shuttle.csv'
        tracked[str(path.relative_to(ROOT)).replace('\\', '/')] = digest(path)
        with path.open(newline='', encoding='utf-8-sig') as stream:
            rows = list(csv.DictReader(stream))
        assert [int(row['frame']) for row in rows] == list(range(clip['decoded_frames']))
        times = np.asarray([float(row['t_s']) for row in rows])
        assert np.isfinite(times).all() and np.all(np.diff(times) > 0)
        decoded_times = np.asarray(source_by_tag[tag]['source_timestamps_s'])
        assert np.max(abs(times - decoded_times)) < 1e-9
        clock[tag] = times
        for c in clip['contacts']:
            lo, hi = c['minimum_reliable_contact_interval_inclusive']
            width = float(times[hi] - times[lo])
            width_rows.append(dict(tag=tag, shot_index=c['shot_index'], interval=[lo, hi],
                                   duration_ms=round(width*1000, 9),
                                   worst_case_50ms_possible_on_continuous_clock=width <= .1 + 1e-12,
                                   feasible_source_frames_for_worst_case_50ms=np.flatnonzero(
                                       np.maximum(abs(times-times[lo]), abs(times-times[hi])) <= .05+1e-12).tolist()))
            if c['representative_reliable']:
                r, old = c['representative_frame'], c['original_frame']
                representative_rows.append(dict(tag=tag, shot_index=c['shot_index'],
                    original_frame=old, representative_frame=r, delta_frames=r-old,
                    delta_ms=float((times[r]-times[old])*1000), model_matches={}))
    model_results = {}
    for name, (folder, report_path, expected_sha) in MODELS.items():
        original_report = load(ROOT / report_path)
        assert original_report['model_sha256'] == expected_sha
        clips = {}
        for clip in proposal['clips']:
            tag, contacts = clip['tag'], clip['contacts']
            times = clock[tag]
            prediction = load(ROOT / 'data/work' / folder / 'predictions' / f'{tag}.json')
            assert prediction['video_sha256'] == clip['video_sha256']
            assert prediction['temporal_model_sha256'] == expected_sha
            csv_key = f'data/work/hit_cut_validation/{tag}/shuttle.csv'
            assert prediction['shuttle_csv_sha256'] == tracked[csv_key]
            assert prediction['frame_index_origin'] == 0
            assert prediction['source_frames'] == len(times)
            events = prediction['events']
            assert all(times[e['frame']] == e['time_s'] and times[e['peak_frame']] == e['peak_time_s'] for e in events)
            assert all(events[i]['frame'] < events[i+1]['frame'] for i in range(len(events)-1))
            previous = original_report['clips'][tag]
            assert [e['frame'] for e in events] == previous['frames']
            bounds = [(times[c['minimum_reliable_contact_interval_inclusive'][0]],
                       times[c['minimum_reliable_contact_interval_inclusive'][1]]) for c in contacts]
            assert all(bounds[i][1] < bounds[i+1][0] for i in range(len(bounds)-1))
            representatives = [c for c in contacts if c['representative_reliable']]
            rep_bounds = [(times[c['representative_frame']],)*2 for c in representatives]
            old_bounds = [(times[c['original_frame']],)*2 for c in contacts]
            scores = {}
            for ms in (50, 100):
                tolerance = ms/1000
                old = score(contacts, old_bounds, events, 'nearest', tolerance)
                cached = previous['original_scores'][f'{ms}ms']
                assert all(old[key] == cached['all_confirmed'][key] for key in ('tp', 'fp', 'fn'))
                old_by_shot = {c['shot_index']: c['original_frame'] for c in contacts}
                assert [(old_by_shot[p['shot_index']], p['detected_frame']) for p in old['matches']] == [
                    (p['reference_frame'], p['detected_frame']) for p in cached['point_matches']]
                nearest = score(contacts, bounds, events, 'nearest', tolerance)
                worst = score(contacts, bounds, events, 'worst', tolerance)
                rep = score(representatives, rep_bounds, events, 'nearest', tolerance)
                by_shot = {c['shot_index']: b for c, b in zip(contacts, bounds)}
                uncertain = []
                for pair in nearest['matches']:
                    lo, hi = by_shot[pair['shot_index']]
                    worst_error = max(abs(pair['detected_time_s']-lo), abs(pair['detected_time_s']-hi))
                    if worst_error > tolerance + 1e-12:
                        uncertain.append(dict(shot_index=pair['shot_index'], detected_frame=pair['detected_frame'],
                                              nearest_ms=pair['distance_ms'], worst_case_ms=worst_error*1000))
                scores[f'{ms}ms'] = dict(original_point=old, nearest_interval=nearest,
                    worst_case_interval=worst, representative_subset_all_predictions=rep,
                    nearest_matched_pairs_sensitive_to_unknown_true_time=uncertain)
                for row in representative_rows:
                    if row['tag'] == tag:
                        matched = next((x for x in rep['matches'] if x['shot_index'] == row['shot_index']), None)
                        row['model_matches'].setdefault(name, {})[f'{ms}ms'] = matched
            clips[tag] = dict(predicted_frames=[e['frame'] for e in events],
                predicted_times_s=[e['time_s'] for e in events], scores=scores,
                original_cached_scores_preserved=previous['original_scores'],
                clock_source=f'data/work/hit_cut_validation/{tag}/shuttle.csv',
                maximum_clock_difference_from_review_decode_s=float(np.max(abs(times-np.asarray(source_by_tag[tag]['source_timestamps_s'])))))
        summary = {}
        for ms in (50, 100):
            key = f'{ms}ms'
            summary[key] = {}
            for metric in ('original_point', 'nearest_interval', 'worst_case_interval', 'representative_subset_all_predictions'):
                rows = [clip['scores'][key][metric] for clip in clips.values()]
                summary[key][metric] = counts(sum(r['tp'] for r in rows),sum(r['reference_count'] for r in rows),sum(r['predicted_count'] for r in rows))
            summary[key]['uncertain_nearest_matched_pairs'] = sum(len(c['scores'][key]['nearest_matched_pairs_sensitive_to_unknown_true_time']) for c in clips.values())
        reps = [match['model_matches'][name]['100ms'] for match in representative_rows]
        signed = [r['signed_point_error_ms'] for r in reps if r]
        summary['representative_localization_100ms_matches'] = dict(matched=len(signed), total=28,
            exact=sum(abs(x)<1e-8 for x in signed), mae_ms=float(np.mean(np.abs(signed))),
            bias_ms=float(np.mean(signed)), signed_error_ms_histogram=dict(sorted(Counter(round(x, 6) for x in signed).items())))
        model_results[name] = dict(model_sha256=expected_sha, prediction_report=report_path,
                                   original_reference_scores_verified=True, summaries=summary, clips=clips)
    for path, expected in tracked.items():
        assert digest(ROOT/path) == expected
    assert digest(ARCHIVE / 'proposal.json') == FROZEN_PROPOSAL_SHA
    report = dict(schema_version=1, created_at_utc=datetime.now(timezone.utc).isoformat(),
        scope='Post-hoc non-blind label-audit sensitivity on three existing training/development videos, not an independent accuracy test. No model inference or adjustment.',
        frozen_proposal_sha256=FROZEN_PROPOSAL_SHA,
        command='D:/Users/hp/anaconda3/python.exe -m data.work.fuzhou_full_reference_review.score_model_sensitivity',
        script_sha256=digest(Path(__file__)), inputs_sha256=tracked,
        methods=dict(clock='Exact time_s from each prediction, checked equal to the existing source CSV clock at its zero-based frame. Reference endpoints use that same full clock; no FPS-derived timing or rounding.',
            nearest_interval='max(lo-t, t-hi, 0), with inclusive endpoints.',
            worst_case_interval='max(abs(t-lo), abs(t-hi)); every possible time in the closed interval must be within tolerance.',
            matching='One-to-one ordered dynamic programming maximizing TP, then minimizing total distance. Every actual score checked against independent unconstrained Hungarian assignment. Synthetic DP checked against exhaustive unordered assignments and existing point scorer.',
            representative_subset='Only the 28 reliable representative points are references, while all predictions remain counted. Predictions of the other 30 real contacts are mechanically FP in this restricted-subset calculation; this is not the full-video false-positive rate. No midpoint is assigned.',
            uncertainty='Nearest and worst-case are optimistic/conservative bounds for frozen uncertainty brackets, not alternative claims of ground-truth model accuracy. Wider intervals make nearest easier and worst-case harder.',
            independence='All three clips are training sources for these candidates. Review was non-blind to historical errors; proposal was frozen before reading these new predictions. Original reports/reference/training files remain unchanged.'),
        validation=tests | dict(actual_scores_checked_with_assignment_oracle=72, all_input_hashes_unchanged=True),
        interval_widths=dict(duration_ms_histogram=dict(sorted(Counter(r['duration_ms'] for r in width_rows).items())),
            duration_exceeds_50ms=sum(r['duration_ms']>.05*1000+1e-9 for r in width_rows),
            cannot_guarantee_50ms_for_any_continuous_prediction=sum(not r['worst_case_50ms_possible_on_continuous_clock'] for r in width_rows),
            impossible_cases=[r for r in width_rows if not r['worst_case_50ms_possible_on_continuous_clock']],
            all_contacts=width_rows),
        representative_reference_differences=dict(count=len(representative_rows),
            unchanged=sum(r['delta_frames']==0 for r in representative_rows),
            changed=sum(r['delta_frames']!=0 for r in representative_rows),
            delta_frames_histogram=dict(sorted(Counter(r['delta_frames'] for r in representative_rows).items())),
            contacts=representative_rows), models=model_results)
    (OUT/'model-sensitivity.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    lines=['# Frozen Fuzhou interval sensitivity','',report['scope'],'',
           'All values are TP / FP / FN. Full-video predictions are retained, one-to-one DP is used, and the original scores below reproduce the archived original-reference counts. No detector was rerun.','',
           '| Model | Tolerance | Original 58 points | Nearest of 58 intervals | Worst case of 58 intervals | 28 representative points, all predictions |',
           '|---|---:|---|---|---|---|']
    for name, result in model_results.items():
        for ms in (50,100):
            row=result['summaries'][f'{ms}ms']
            cells=[' / '.join(str(row[m][k]) for k in ('tp','fp','fn')) for m in ('original_point','nearest_interval','worst_case_interval','representative_subset_all_predictions')]
            lines.append(f'| {name} | {ms} ms | '+' | '.join(cells)+' |')
    lines += ['', '**The representative-only column is a restricted-reference diagnostic:** the other 30 real contacts are not references, so their predictions are mechanically counted as FP. It is not the full-video false-positive rate. No representative or midpoint was invented for the 30 interval-only contacts.','',
              'Nearest distance gives an optimistic bound; worst-case distance requires the prediction to be within tolerance of every possible contact time in the bracket. Neither bound is an independent accuracy claim.','',
              f'Interval durations (last endpoint minus first, not inclusive frame count): {report["interval_widths"]["duration_ms_histogram"]} ms. {report["interval_widths"]["duration_exceeds_50ms"]} intervals span more than 50 ms. Four intervals span 120 ms, making a 50 ms worst-case guarantee impossible for any continuous-time prediction; an 80 ms interval permits only its central source frame on this 25 fps clock.','',
              '| Model | 50 ms nearest pairs whose truth remains uncertain | 100 ms uncertain pairs | Representative exact / 28 | Representative MAE at 100 ms |',
              '|---|---:|---:|---:|---:|']
    for name,result in model_results.items():
        summ=result['summaries']; rep=summ['representative_localization_100ms_matches']
        lines.append(f'| {name} | {summ["50ms"]["uncertain_nearest_matched_pairs"]} | {summ["100ms"]["uncertain_nearest_matched_pairs"]} | {rep["exact"]} / 28 | {rep["mae_ms"]:.2f} ms |')
    diff=report['representative_reference_differences']
    lines += ['',f'Of the 28 defensible representatives, {diff["unchanged"]} equal the old frame and {diff["changed"]} differ. Signed representative-minus-old frame histogram: {diff["delta_frames_histogram"]}. Per-contact signed model errors, exact matched frames, unmatched references, all unmatched predictions, clocks, and source hashes are in `model-sensitivity.json`.','',
              'Validation: 200 random point cases agree with the existing event scorer; 400 random interval cases agree with exhaustive unordered matching; all actual scores agree in cardinality and distance with independent assignment. Input/proposal hashes were checked before and after.']
    (OUT/'model-sensitivity.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({name:result['summaries'] for name,result in model_results.items()},indent=2))


if __name__ == '__main__':
    main()
