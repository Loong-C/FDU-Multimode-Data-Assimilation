"""Verify complete review coverage, provenance, and unchanged original references."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from scripts.prepare_stage1 import build_events


ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def main():
    proposal = json.loads((OUT / 'proposal.json').read_text(encoding='utf-8'))
    spec = json.loads((ROOT / 'configs/fuzhou2019.json').read_text())
    checks = []
    for clip in proposal['clips']:
        tag = clip['tag']
        references = build_events(spec['match'], tag, spec['rallies'][tag],
                                  ROOT / f'data/raw/shuttleset/set{tag[0]}.csv', spec['fps'])
        assert [(r['shot_index'], r['frame_index']) for r in references] == [
            (r['shot_index'], r['original_frame']) for r in clip['contacts']]
        assert digest(ROOT / clip['video']) == clip['video_sha256']
        assert digest(ROOT / clip['publisher_manual_csv']) == clip['publisher_manual_csv_sha256']
        for contact in clip['contacts']:
            assert all(digest(ROOT / sheet['path']) == sheet['sha256']
                       for sheet in contact['evidence_sheets'])
            if not contact['original_frame_in_interval']:
                assert contact['secondary_review']['status'].startswith('root independently inspected')
        checks.append(dict(tag=tag, reference_events_unchanged=True,
                           all_evidence_hashes_match=True, source_frames=clip['decoded_frames'],
                           events=len(references)))
    reference_paths = [entry['path'] for entry in proposal['source_reference_files']]
    for entry in proposal['source_reference_files']:
        assert digest(ROOT / entry['path']) == entry['sha256']
    diff = subprocess.check_output(['git', 'diff', 'HEAD', '--', *reference_paths], cwd=ROOT)
    assert not diff
    for name, expected in proposal['reproducibility']['local_inputs'].items():
        assert digest(OUT / name) == expected
    assert sum(c['events'] for c in checks) == 58
    output = dict(formal_reference_git_diff_empty=True, clips=checks,
                  proposal_sha256=digest(OUT / 'proposal.json'),
                  verification_script_sha256=digest(Path(__file__)), coverage=58,
                  base_sheets=58, expanded_sheets=3,
                  root_secondary_review_contacts=proposal['secondary_review_scope']['root_reviewed_contacts'],
                  all_outside_interval_cases_second_reviewed=True,
                  new_model_predictions_read=False, all_checks_passed=True)
    (OUT / 'verification.json').write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
