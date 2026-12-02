"""Join manual pixel-review notes to immutable source references and evidence hashes."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def main():
    sources=json.loads((OUT/'sources.json').read_text(encoding='utf-8'))
    notes=json.loads((OUT/'review-notes.json').read_text(encoding='utf-8'))
    secondary_path=OUT/'secondary-review.json'
    secondary=json.loads(secondary_path.read_text(encoding='utf-8')) if secondary_path.exists() else {}
    clips=[]
    for source in sources['clips']:
        tag=source['tag']
        assert sha(ROOT/source['video'])==source['video_sha256']
        assert sha(ROOT/source['publisher_manual_csv'])==source['publisher_manual_csv_sha256']
        events=[]
        for note,evidence in zip(notes['clips'][tag],source['contacts'],strict=True):
            shot,lo,hi,point,reliable,side,explanation=note
            old=evidence['original_event']
            assert shot==old['shot_index'] and 0<=lo<=hi<source['frames']
            assert (point is None and not reliable) or lo<=point<=hi
            assert len(evidence['reviewed_source_frames'])>=8
            assert evidence['reviewed_source_frames']==list(range(evidence['reviewed_source_frames'][0],evidence['reviewed_source_frames'][-1]+1))
            assert lo in evidence['reviewed_source_frames'] and hi in evidence['reviewed_source_frames']
            assert sha(ROOT/evidence['sheet'])==evidence['sheet_sha256']
            sheets=[evidence['sheet']]
            sheets += [str(p.relative_to(ROOT)).replace('\\','/') for p in sorted((OUT/tag).glob(f'contact-{shot:02d}-*-custom.jpg'))]
            events.append(dict(shot_index=shot, existence='confirmed',
                existence_basis='Original source-pixel racket action and consistent rally/ball-flight context; no automated contact or ball predictor used.',
                side=side, original_frame=old['frame_index'], original_timing_method=old['timing_method'],
                original_mapped_shuttleset_frame=old['mapped_frame'],
                minimum_reliable_contact_interval_inclusive=[lo,hi],
                representative_frame=point, representative_reliable=reliable,
                interval_only=not reliable, original_frame_in_interval=lo<=old['frame_index']<=hi,
                original_distance_to_interval_frames=max(lo-old['frame_index'],old['frame_index']-hi,0),
                source_pixel_evidence=explanation,
                inspected_base_frames=evidence['reviewed_source_frames'],
                evidence_sheets=[dict(path=p,sha256=sha(ROOT/p)) for p in sheets],
                secondary_review=secondary.get(tag,{}).get(str(shot),dict(status='not yet independently reviewed by root'))))
        assert len(events)=={'1_03_02':16,'2_02_05':18,'3_18_17':24}[tag]
        outside=[e['shot_index'] for e in events if not e['original_frame_in_interval']]
        clips.append(dict(tag=tag,video=source['video'],video_sha256=source['video_sha256'],
            publisher_manual_csv=source['publisher_manual_csv'],publisher_manual_csv_sha256=source['publisher_manual_csv_sha256'],
            fps=source['fps'],decoded_frames=source['frames'],contacts=events,
            summary=dict(original_contacts=len(events),confirmed_contacts=len(events),original_frames_inside_intervals=len(events)-len(outside),
                         original_frames_outside_intervals=len(outside),outside_shot_indices=outside,
                         reliable_representatives=sum(e['representative_reliable'] for e in events))))
    rows=[e for c in clips for e in c['contacts']]
    assert len(rows)==58
    report=dict(schema_version=1,created_at_utc=datetime.now(timezone.utc).isoformat(),status='review proposal only; existing reference and training supervision unchanged',
        scope='Complete source-pixel timing review of all original 58 contacts in three existing development Fuzhou clips, not a search for only model errors.',
        blinding=dict(blind=False,prior_knowledge='Reviewer had historical model error exposure, including 1_03_02 f76 versus f79, 3_18_17 f450/f506/f519 uncertainty. Original reference locations were used to select neighborhoods.',
                      new_model_frame_predictions_read=False,automatic_ball_or_contact_predictions_used_as_evidence=False,
                      bfmd_test_legacy_or_new_v3_opened=False),
        method=dict(initial_neighborhood='Every original frame plus/minus 5 consecutive decoded frames; clip start limits 1_03_02 #1 to f0–7.',
                    image_source='Unaltered original MP4 pixels cropped for visibility, JPEG quality 97; auxiliary header contains publisher manual ball CSV coordinates and visibility.',
                    contact_interval='Inclusive zero-based source-frame uncertainty bracket, the narrowest judged reliable after this review; not an exact subframe contact timestamp.',
                    representative='A defensible closest source frame when visible ball/racket proximity and before/after motion support it. A representative within a two/three-frame bracket is not a claim of exact continuous-time impact. Null means interval-only; do not force a hard point label.',
                    absence_of_direct_collision='For occluded/blurred contacts, existence may be confirmed from motion and rally context while timing remains interval-only. Publisher manual coordinates are auxiliary, not ground truth for precise contact.'),
        preservation=dict(changes_to_frozen_references=False,changes_to_training_targets=False,model_rescoring_performed=False),
        secondary_review_scope=secondary.get('_scope',{}),
        source_reference_files=[dict(path=p,sha256=sha(ROOT/p)) for p in ('configs/fuzhou2019.json','data/raw/shuttleset/set1.csv','data/raw/shuttleset/set2.csv','data/raw/shuttleset/set3.csv')],
        reproducibility=dict(frame_extraction_command='D:/Users/hp/anaconda3/python.exe -m data.work.fuzhou_full_reference_review.contact_sheets',
            proposal_assembly_command='D:/Users/hp/anaconda3/python.exe -m data.work.fuzhou_full_reference_review.assemble_proposal',
            reference_extraction_dependencies={p:sha(ROOT/p) for p in ('scripts/prepare_stage1.py','scripts/fetch_tracknetv3.py')},
            expanded_sheet_commands=[
                'D:/Users/hp/anaconda3/python.exe -m data.work.fuzhou_full_reference_review.contact_sheets --tag 2_02_05 --shot 12 --crop 480 100 880 650',
                'D:/Users/hp/anaconda3/python.exe -m data.work.fuzhou_full_reference_review.contact_sheets --tag 2_02_05 --shot 18 --radius 9 --crop 270 100 670 660',
                'D:/Users/hp/anaconda3/python.exe -m data.work.fuzhou_full_reference_review.contact_sheets --tag 3_18_17 --shot 9 --radius 10 --crop 520 100 1000 700'],
            local_inputs={p:sha(OUT/p) for p in ('contact_sheets.py','assemble_proposal.py','review-notes.json','sources.json','secondary-review.json')}),
        summary=dict(original_contacts=58,confirmed_contacts=sum(e['existence']=='confirmed' for e in rows),
            reliable_representatives=sum(e['representative_reliable'] for e in rows),interval_only_contacts=sum(e['interval_only'] for e in rows),
            original_frames_inside_intervals=sum(e['original_frame_in_interval'] for e in rows),
            original_frames_outside_intervals=sum(not e['original_frame_in_interval'] for e in rows),
            interval_width_histogram_frames=dict(sorted(Counter(e['minimum_reliable_contact_interval_inclusive'][1]-e['minimum_reliable_contact_interval_inclusive'][0]+1 for e in rows).items())),
            by_original_timing_method={method:dict(count=sum(e['original_timing_method']==method for e in rows),outside=sum(e['original_timing_method']==method and not e['original_frame_in_interval'] for e in rows)) for method in ('video_review','rally_offset')}),
        clips=clips)
    (OUT/'proposal.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    lines=['# Three-clip Fuzhou source-pixel timing proposal','',
        'This is a non-blind review of all 58 original contacts, not a model-based relabelling. No frozen reference, training target, or original evaluation report was changed. Pixel timing uncertainty is retained as an interval. A blank representative is intentional. Root independently reviewed only the 21 explicitly listed contacts (4 + 7 + 10), not all 58.','',
        f'Confirmed contacts: 58. Defensible representative frames: {report["summary"]["reliable_representatives"]}; interval-only contacts: {report["summary"]["interval_only_contacts"]}. Original frames outside the proposed intervals: {report["summary"]["original_frames_outside_intervals"]}/58, all from the 42 rally-offset references; all 16 previously pixel-reviewed references remain within their intervals. These are timing-review findings, not model evaluation scores.','',
        '| Clip | Shot | Old frame | Reliable interval | Representative | Old inside |','|---|---:|---:|---|---:|---|']
    for clip in clips:
        for e in clip['contacts']:
            lo,hi=e['minimum_reliable_contact_interval_inclusive']
            lines.append(f'| {clip["tag"]} | {e["shot_index"]} | {e["original_frame"]} | {lo}–{hi} | {e["representative_frame"] if e["representative_frame"] is not None else ""} | {"yes" if e["original_frame_in_interval"] else "NO"} |')
    lines += ['', 'Full evidence, source hashes, uncertainty, and review status are in `proposal.json`; every contact has a numbered source-pixel sheet. Run the commands recorded there from the repository root to reproduce extraction. Automatic model predictions were not used as evidence.']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(report['summary'],indent=2))


if __name__=='__main__':
    main()
