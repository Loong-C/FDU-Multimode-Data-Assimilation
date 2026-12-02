"""Regression checks for the optional, frozen Fuzhou training-label overlay.

Synthetic trajectories/clocks only. No video inference or training is run.
Run: python -m scripts.validate_hit_reviewed_training
"""

import copy
from contextlib import ExitStack, redirect_stdout
import importlib
import io
from hashlib import sha256
import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import hit_reviewed_training as reviewed
from scripts import train_hit_raw_adaptation as adaptation
from scripts.train_hit_rally import build_sequence_targets, compute_loss


def fixtures(*, nonuniform=False):
    proposal = json.loads(reviewed.DEFAULT_PROPOSAL.read_bytes())
    records, provenance = [], []
    for clip in proposal["clips"]:
        n, tag = clip["decoded_frames"], clip["tag"]
        if nonuniform:
            times = 37.125 + np.r_[0., np.cumsum(np.resize([.031, .043, .039], n-1))]
        else:
            times = np.arange(n, dtype=float) / 25
        frames = np.asarray([c["original_frame"] for c in clip["contacts"]], dtype=int)
        mask = np.ones(n, dtype=bool)
        mask[[0, n-1]] = False
        disputed = [(445, 460)] if tag == "3_18_17" else []
        for lo, hi in disputed:
            mask[lo:hi] = False
        for variant in reviewed.VARIANTS:
            xy = np.column_stack((times*17, times*8))
            xy[20:24] = np.nan
            records.append(dict(id=f"{tag}/{variant}", match=tag, split="train",
                fps=9_999 if nonuniform else 25, times_s=times, xy_px=xy,
                image_size=(1280,720), visual_frames=frames,
                hits_s=times[frames], loss_mask=mask, bounces_s=np.array([])))
        provenance.append(dict(id=tag, group="fuzhou", use="training", contacts=len(frames),
            source_sha256=clip["video_sha256"], cache_sha256={"fixture": "unchanged"},
            excluded_loss_frames=np.flatnonzero(~mask).tolist(),
            disputed_reference_windows=disputed))
    # Twelve additional clips, two variants each, stand in for any unrelated
    # records. Their shape/content need not resemble the reviewed full clips.
    for index in range(12):
        tag = f"unrelated-{index}"
        for variant in reviewed.VARIANTS:
            records.append(dict(id=f"{tag}/{variant}", match=tag, payload=np.array([index,np.nan]),
                                metadata={"keep": [1, 2, 3]}))
        provenance.append(dict(id=tag, opaque_payload=[index, "do not touch"]))
    return records, provenance, proposal


class ReviewedTrainingTests(unittest.TestCase):
    def test_counts_no_mutation_track_enhanced_and_other_twelve_clips(self):
        records, provenance, proposal = fixtures()
        original_bytes = pickle.dumps((records, provenance))
        changed, changed_provenance, audit = reviewed.apply_fuzhou_review(records, provenance)
        self.assertEqual(pickle.dumps((records, provenance)), original_bytes)
        self.assertEqual(audit["counts"]["original_unique_contacts"], 58)
        self.assertEqual(audit["counts"]["reviewed_unique_point_contacts"], 28)
        self.assertEqual(audit["counts"]["excluded_unique_interval_contacts"], 30)
        self.assertEqual(audit["counts"]["moved_unique_representatives"], 18)
        self.assertEqual(audit["counts"]["unchanged_records"], 24)
        for first, second in zip(records[6:], changed[6:]):
            self.assertIs(first, second)
        for first, second in zip(provenance[3:], changed_provenance[3:]):
            self.assertIs(first, second)
        for i in range(6):
            self.assertIsNot(records[i], changed[i])
            self.assertIs(records[i]["times_s"], changed[i]["times_s"])
            self.assertIs(records[i]["xy_px"], changed[i]["xy_px"])
            for key in ("visual_frames", "hits_s", "loss_mask"):
                self.assertFalse(np.shares_memory(records[i][key], changed[i][key]))
            self.assertFalse(np.any(changed[i]["loss_mask"] & ~records[i]["loss_mask"]))
        for a, b in ((0,1),(2,3),(4,5)):
            for key in ("visual_frames", "hits_s", "loss_mask"):
                np.testing.assert_array_equal(changed[a][key], changed[b][key])
                self.assertFalse(np.shares_memory(changed[a][key], changed[b][key]))
        for clip, updated in zip(proposal["clips"], changed_provenance[:3]):
            self.assertEqual(updated["contacts"], sum(c["representative_reliable"] for c in clip["contacts"]))

    def test_nonzero_nonuniform_clock_is_indexed_not_divided_by_fps(self):
        records, provenance, _ = fixtures(nonuniform=True)
        changed, _, audit = reviewed.apply_fuzhou_review(records, provenance)
        for record in changed[:6]:
            np.testing.assert_array_equal(record["hits_s"],record["times_s"][record["visual_frames"]])
            self.assertTrue((record["hits_s"] > 37).all())
        for clip in audit["clips"]:
            record = next(r for r in changed if r["id"] == f"{clip['id']}/track")
            times = record["times_s"]
            for window in clip["interval_exclusions"]:
                low, high = window["old_and_interval_envelope_inclusive"]
                expected = np.flatnonzero((times >= times[low]-.12-1e-9) & (times <= times[high]+.12+1e-9))
                self.assertEqual(window["excluded_source_frames"],expected.tolist())

    def test_interval_contacts_are_excluded_from_loss_not_negative_examples(self):
        records, provenance, proposal = fixtures()
        changed, _, audit = reviewed.apply_fuzhou_review(records, provenance)
        for clip, clip_audit in zip(proposal["clips"], audit["clips"]):
            record = next(r for r in changed if r["id"] == f"{clip['tag']}/track")
            times, mask = record["times_s"], record["loss_mask"]
            self.assertEqual(record["visual_frames"].tolist(), [c["representative_frame"] for c in clip["contacts"] if c["representative_reliable"]])
            for contact in clip["contacts"]:
                if contact["representative_reliable"]:
                    continue
                self.assertNotIn(contact["original_frame"],record["visual_frames"])
                low, high = contact["minimum_reliable_contact_interval_inclusive"]
                for visual in {contact["original_frame"], *range(low, high+1)}:
                    for departure in {visual,min(visual+1,len(times)-1)}:
                        old_single_target = build_sequence_targets(times, np.array([times[departure]]), np.array([]))
                        self.assertFalse(np.any(mask & (old_single_target[:,5] > 0)))
            y = torch.tensor(build_sequence_targets(times,record["hits_s"],record["bounces_s"]))[None]
            logits = torch.zeros((1,len(times),5),requires_grad=True)
            loss = compute_loss(logits,y,torch.tensor(mask,dtype=torch.float32)[None])
            loss.backward()
            excluded = clip_audit["interval_excluded_source_frames"]
            self.assertTrue(torch.all(logits.grad[0,excluded] == 0))
            self.assertGreater(float(logits.grad[0,mask].abs().sum()),0)

    def test_existing_disputed_mask_and_representative_conflict_stay_masked(self):
        records, provenance, _ = fixtures()
        changed, updated, audit = reviewed.apply_fuzhou_review(records,provenance)
        clip = next(c for c in audit["clips"] if c["id"] == "3_18_17")
        for variant in reviewed.VARIANTS:
            record = next(r for r in changed if r["id"] == f"3_18_17/{variant}")
            self.assertIn(453,record["visual_frames"])
            self.assertFalse(record["loss_mask"][445:460].any())
            self.assertIn(453,[r["representative_frame"] for r in clip["variants"][variant]["representative_existing_mask_conflicts"]])
            self.assertTrue(any(r["representative_frame"]==453 and r["target_conflicts_with_existing_mask"] for r in clip["variants"][variant]["representative_departure_support_conflicts"]))
        self.assertEqual(updated[2]["disputed_reference_windows"],provenance[2]["disputed_reference_windows"])
        self.assertEqual(updated[2]["excluded_loss_frames"],provenance[2]["excluded_loss_frames"])

    def test_extra_existing_masks_never_reopened_and_partial_support_reported(self):
        records, provenance, _ = fixtures()
        # Point146 remains supervised, but its possible departure147 does not.
        records[0]["loss_mask"][147] = False
        changed, _, audit = reviewed.apply_fuzhou_review(records,provenance)
        self.assertTrue(changed[0]["loss_mask"][146])
        self.assertFalse(changed[0]["loss_mask"][147])
        rows = audit["clips"][0]["variants"]["track"]["representative_departure_support_conflicts"]
        self.assertTrue(any(r["representative_frame"]==146 and r["possible_departure_frame"]==147 and r["target_conflicts_with_existing_mask"] for r in rows))

    def test_wrong_video_hash_rejected_atomically(self):
        records, provenance, _ = fixtures()
        provenance[1]["source_sha256"] = "0"*64
        original = pickle.dumps((records,provenance))
        with self.assertRaisesRegex(ValueError,"video hash"):
            reviewed.apply_fuzhou_review(records,provenance)
        self.assertEqual(pickle.dumps((records,provenance)),original)

    def test_changed_original_reference_rejected(self):
        records, provenance, _ = fixtures()
        records[0]["visual_frames"] = records[0]["visual_frames"].copy()
        records[0]["visual_frames"][4] = 79
        records[0]["hits_s"] = records[0]["times_s"][records[0]["visual_frames"]]
        with self.assertRaisesRegex(ValueError,"visual_frames differ"):
            reviewed.apply_fuzhou_review(records,provenance)

    def test_wrong_clock_hits_rejected(self):
        records, provenance, _ = fixtures(nonuniform=True)
        records[0]["hits_s"] = records[0]["visual_frames"] / 25
        with self.assertRaisesRegex(ValueError,"hits_s"):
            reviewed.apply_fuzhou_review(records,provenance)

    def test_tampered_proposal_rejected_even_if_json_equivalent(self):
        records, provenance, _ = fixtures()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"proposal.json"
            path.write_bytes(reviewed.DEFAULT_PROPOSAL.read_bytes()+b"\n")
            with self.assertRaisesRegex(ValueError,"byte hash"):
                reviewed.apply_fuzhou_review(records,provenance,proposal_path=path)

    def test_missing_duplicate_or_inconsistent_target_records_rejected(self):
        for change in (lambda rows: rows.pop(0),lambda rows: rows.append(rows[0]),
                       lambda rows: rows[0].update(id="1_03_02/perturbed"),
                       lambda rows: rows[0].update(match="another-video")):
            records, provenance, _ = fixtures()
            change(records)
            with self.assertRaises(ValueError):
                reviewed.apply_fuzhou_review(records,provenance)

    def test_reopened_disputed_window_rejected(self):
        records, provenance, _ = fixtures()
        records[4]["loss_mask"][453] = True
        with self.assertRaisesRegex(ValueError,"reopened"):
            reviewed.apply_fuzhou_review(records,provenance)

    def test_large_native_clock_gap_rejected_if_departure_support_escapes_margin(self):
        records, provenance, _ = fixtures()
        for r in records[:2]:
            r["times_s"] = r["times_s"].copy()
            r["times_s"][5:] += .5
            r["hits_s"] = r["times_s"][r["visual_frames"]]
        with self.assertRaisesRegex(ValueError,"offset support outside"):
            reviewed.apply_fuzhou_review(records,provenance)

    def test_repeated_application_rejected_instead_of_silently_reinterpreted(self):
        records, provenance, _ = fixtures()
        changed, changed_provenance, _ = reviewed.apply_fuzhou_review(records,provenance)
        with self.assertRaises(ValueError):
            reviewed.apply_fuzhou_review(changed,changed_provenance)

    def test_import_does_not_apply_overlay_or_read_the_proposal(self):
        records, provenance, _ = fixtures()
        original = pickle.dumps((records,provenance))
        with patch.object(Path,"read_bytes",side_effect=AssertionError("Import read an input")):
            importlib.reload(reviewed)
        self.assertEqual(pickle.dumps((records,provenance)),original)
        self.assertNotIn("reviewed_training_overlay",records[0])

    def test_entry_point_trains_reviewed_targets_but_both_diagnostics_keep_original_labels(self):
        self._check_main_routing(enabled=True)

    def test_default_entry_point_never_calls_helper_and_keeps_original_training_targets(self):
        self._check_main_routing(enabled=False)

    def _check_main_routing(self, *, enabled):
        records, provenance, _ = fixtures()
        original = pickle.dumps((records,provenance))
        expected_labels = [r["visual_frames"].copy() for r in records[:6]]
        diagnostic_calls, training_calls = [], []

        def raw_metrics(rows, model):
            diagnostic_calls.append(rows)
            self.assertIs(rows,records)
            for row, expected in zip(rows[:6],expected_labels):
                np.testing.assert_array_equal(row["visual_frames"],expected)
                self.assertNotIn("reviewed_training_overlay",row)
            return {"original_reference_contacts_per_variant":58}

        def build_dataset(bfmd, raw, teacher, repeats, **kwargs):
            training_calls.append(raw)
            count = sum(len(row["visual_frames"]) for row in raw[:6])
            self.assertEqual(count,56 if enabled else 116)
            if enabled:
                self.assertIsNot(raw,records)
                self.assertTrue(all("reviewed_training_overlay" in row for row in raw[:6]))
            else:
                self.assertIs(raw,records)
            return [], {"fixture_sequences":0}, []

        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            output = Path(folder)/"fixture.npz"
            arguments = ["train_hit_raw_adaptation", "--output", str(output), "--device", "cpu"]
            if enabled:
                arguments.append("--fuzhou-review")
            stack.enter_context(patch.object(sys,"argv",arguments))
            stack.enter_context(patch.object(adaptation.rhm,"load_model",return_value={"norm_scope":"frame","version":3,"networks":[]}))
            stack.enter_context(patch.object(adaptation.torch,"set_num_threads"))
            stack.enter_context(patch.object(adaptation,"training_serve_visibility",return_value={"long_probability_within_delayed_augmentation":0.}))
            stack.enter_context(patch.object(adaptation,"load_raw_training",return_value=(records,provenance)))
            stack.enter_context(patch.object(adaptation.training,"iter_rich_rallies",return_value=[]))
            stack.enter_context(patch.object(adaptation,"raw_metrics",side_effect=raw_metrics))
            stack.enter_context(patch.object(adaptation,"build_dataset",side_effect=build_dataset))
            stack.enter_context(patch.object(adaptation.training,"score_validation_groups",return_value=[[],[],[]]))
            stack.enter_context(patch.object(adaptation.training,"evaluate_policy_grid",return_value={"objective":0.}))
            stack.enter_context(patch.object(adaptation.training,"detailed_dev_metrics",return_value={}))
            stack.enter_context(patch.object(adaptation.rhm,"save_model",side_effect=lambda path,*args: path.write_bytes(b"mock serialization; no training")))
            stack.enter_context(patch.object(adaptation,"digest",return_value="fixture-hash"))
            helper = stack.enter_context(patch.object(reviewed,"apply_fuzhou_review",wraps=reviewed.apply_fuzhou_review))
            with redirect_stdout(io.StringIO()):
                adaptation.main()
            helper.assert_called_once_with(records,provenance) if enabled else helper.assert_not_called()
            result = json.loads(output.with_suffix(".validation.json").read_text())
            self.assertEqual(result["raw_training_baseline"],result["raw_training_after"])
            if enabled:
                self.assertEqual(result["reviewed_raw_training_sources"]["proposal_sha256"],reviewed.PROPOSAL_SHA256)
                self.assertEqual(sum(r["contacts"] for r in result["raw_training_sources"][:3]),28)
            else:
                self.assertIsNone(result["reviewed_raw_training_sources"])
                self.assertEqual(sum(r["contacts"] for r in result["raw_training_sources"][:3]),58)
        self.assertEqual(len(diagnostic_calls),2)
        self.assertEqual(len(training_calls),1)
        self.assertEqual(pickle.dumps((records,provenance)),original)


def audit_real(output):
    """Load existing nine-clip raw caches and audit the overlay without training."""
    paths = [Path(__file__), Path(reviewed.__file__), Path(adaptation.__file__), reviewed.DEFAULT_PROPOSAL]
    hashes = {str(p.relative_to(reviewed.ROOT)).replace("\\", "/"):sha256(p.read_bytes()).hexdigest() for p in paths}
    torch.set_num_threads(2)
    records, provenance = adaptation.load_raw_training()
    before = pickle.dumps((records,provenance))
    changed, changed_provenance, audit = reviewed.apply_fuzhou_review(records,provenance)
    if pickle.dumps((records,provenance)) != before:
        raise AssertionError("Overlay mutated actual loader inputs")
    for old, new in zip(records,changed):
        if old["match"] not in reviewed.TAGS and old is not new:
            raise AssertionError("An unrelated loader record was replaced")
    for path, expected in hashes.items():
        if sha256((reviewed.ROOT/path).read_bytes()).hexdigest() != expected:
            raise AssertionError(f"Source changed during actual loader audit: {path}")
    result = dict(command="D:/Users/hp/anaconda3/python.exe -m scripts.validate_hit_reviewed_training --audit-real " + str(output),
        source_sha256=hashes, raw_loader_source_clips=len(provenance), raw_loader_records=len(records),
        model_training_run=False, hit_model_inference_run=False,
        original_inputs_unchanged=True, unrelated_records_same_objects=True,
        source_files_unchanged=True, original_provenance=provenance,
        reviewed_provenance=changed_provenance, audit=audit)
    output = Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(audit["counts"],indent=2))
    for clip in audit["clips"]:
        print(clip["id"],json.dumps({v:{"preexisting":len(row["preexisting_excluded_frames"]),
            "newly_excluded":len(row["newly_excluded_frames"]),"final_excluded":len(row["final_excluded_frames"]),
            "point_conflicts":row["representative_existing_mask_conflicts"],
            "new_point_conflicts":row["representative_new_mask_conflicts"]} for v,row in clip["variants"].items()}))


if __name__ == "__main__":
    if len(sys.argv)>1 and sys.argv[1] == "--audit-real":
        import argparse
        parser = argparse.ArgumentParser(description="Audit actual loader/overlay without training")
        parser.add_argument("--audit-real",required=True,type=Path)
        audit_real(parser.parse_args().audit_real)
    else:
        unittest.main()
