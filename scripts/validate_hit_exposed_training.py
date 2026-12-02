"""Regression checks for sparse supervision on the opened native-v2 clips."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import hit_exposed_training as promoted
from scripts import train_hit_raw_adaptation as adaptation


def fixture():
    n = 60
    times = 9 + np.arange(n) / 25
    xy = np.column_stack((100 + np.arange(n), 200 - np.arange(n)))
    main = np.ones(n, dtype=bool)
    main[20:25] = False
    clip = dict(
        id="synthetic",
        decoded_frames=n,
        fps=25,
        left_truncated=True,
        contacts=[dict(frame=f) for f in (8, 16, 22, 40)],
        confirmed_no_contact_windows=[
            dict(start_frame=0, end_frame_exclusive=2),
            dict(start_frame=24, end_frame_exclusive=30),
            dict(start_frame=44, end_frame_exclusive=55),
        ],
        interval_only_contacts=[dict(range_inclusive=[29, 31])],
        uncertain_contacts=[dict(range_inclusive=[48, 50])],
    )
    return clip, times, xy, xy + 1.0, main, (640, 360)


class PromotedRawTests(unittest.TestCase):
    def test_source_clock_and_sparse_masks_in_both_variants(self):
        records, p = promoted.records_from_clip(*fixture())
        self.assertEqual(len(records), 4)
        first, second = records[0], records[2]
        self.assertEqual((first["source_start_frame"], first["source_stop_frame_exclusive"]), (0, 20))
        self.assertEqual((second["source_start_frame"], second["source_stop_frame_exclusive"]), (25, 60))
        np.testing.assert_array_equal(second["times_s"], fixture()[1][25:])
        np.testing.assert_array_equal(second["visual_frames"], [15])
        np.testing.assert_array_equal(second["hits_s"], fixture()[1][[40]])
        np.testing.assert_array_equal(records[2]["loss_mask"], records[3]["loss_mask"])
        np.testing.assert_array_equal(records[3]["xy_px"], fixture()[3][25:])
        self.assertEqual(p["omitted_point_frames"], [22])
        self.assertEqual(set(p["off_main_view_frames"]), set(range(20, 25)))
        self.assertTrue(first["loss_mask"][:2].all())
        self.assertFalse(first["loss_mask"][2:8].any())
        self.assertTrue(first["loss_mask"][8:12].all())
        self.assertEqual(p["excluded_ranges"][0]["padded_inclusive"], [26, 34])
        self.assertEqual(p["excluded_ranges"][1]["padded_inclusive"], [45, 53])
        self.assertTrue(second["loss_mask"][0])  # Reviewed negative at source 25.
        self.assertFalse(second["loss_mask"][1:15].any())
        self.assertTrue(second["loss_mask"][19])  # Source 44, confirmed negative.
        self.assertFalse(second["loss_mask"][20:29].any())  # Uncertain overrides negative.
        self.assertTrue(second["loss_mask"][29])
        self.assertIn(59, p["unsupervised_source_frames"])

    def test_raw_encoder_uses_soft_auxiliary_targets_and_local_departure(self):
        record = promoted.records_from_clip(*fixture())[0][2]
        n = len(record["times_s"])
        predictions = dict(
            clean_seen=np.ones(n, dtype=bool),
            p_serve=np.full(n, 0.17),
            p_bounce=np.full(n, 0.23),
            p_live=np.full(n, 0.81),
        )
        runs = [(np.arange(n), record["times_s"], np.zeros((n, 3)), None)]
        with (
            patch.object(adaptation.rhm, "score_track", return_value=predictions),
            patch.object(adaptation.rhm, "macro_runs", return_value=runs),
            patch.object(adaptation.rhm, "encode_inputs", return_value=np.zeros((n, 3), dtype=np.float32)),
        ):
            samples, conversion = adaptation.encode_record(record, {}, raw=True)
        y = samples[0][1].numpy()
        np.testing.assert_allclose(y[:, 1], 0.17)
        np.testing.assert_allclose(y[:, 2], 0.23)
        np.testing.assert_allclose(y[:, 3], 0.81)
        self.assertEqual(conversion["shifted_contacts"], 1)
        self.assertEqual(y[16, 0], 1)  # Source frame 41 is visible departure after source contact 40.
        self.assertEqual(y[16, 6], 1)
        self.assertEqual(y[0, 6], 1)
        self.assertLess(y[0, 0], 1e-8)
        self.assertEqual(y[25, 6], 0)  # Unknown source frame 50 cannot be a supervised negative.

    def test_negative_only_shot_has_empty_hits_and_no_synthetic_serve(self):
        clip, t, raw, enhanced, main, size = fixture()
        clip["contacts"] = []
        records, _ = promoted.records_from_clip(clip, t, raw, enhanced, main, size)
        for rec in records:
            self.assertEqual(len(rec["visual_frames"]), 0)
            self.assertEqual(len(rec["hits_s"]), 0)
        self.assertEqual(records[0]["loss_mask"].sum(), 2)
        self.assertEqual(records[2]["loss_mask"].sum(), 3)

    def test_conflicting_certified_window_and_point_is_rejected(self):
        clip, *inputs = fixture()
        clip["confirmed_no_contact_windows"].append(dict(start_frame=7, end_frame_exclusive=9))
        with self.assertRaisesRegex(ValueError, "confirmed negative"):
            promoted.records_from_clip(clip, *inputs)

    def test_manifest_pin_is_lf_canonical_and_rejects_edited_content(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "fixture.json"
            p.write_bytes(b'{\r\n"a":1\r\n}\r\n')
            checksum = promoted.hashlib.sha256(b'{\n"a":1\n}\n').hexdigest()
            self.assertEqual(promoted.sealed_json(p, checksum), {"a": 1})
            p.write_bytes(b'{"a":2}')
            with self.assertRaisesRegex(ValueError, "Unexpected frozen"):
                promoted.sealed_json(p, checksum)

    def test_self_consistent_cue_cache_must_also_match_first_report(self):
        manifest = promoted.sealed_json(promoted.MANIFEST, promoted.MANIFEST_LF_SHA256)
        sha = manifest["clips"][0]["video_sha256"]
        with (
            patch.object(promoted, "digest", return_value=sha),
            patch.object(promoted.visual, "read_player_cue_cache", return_value=({}, "different-cue-hash")),
            patch.object(promoted.visual, "enhance_shuttle_from_heatmaps") as enhance,
        ):
            with self.assertRaisesRegex(ValueError, "differs from the frozen run"):
                promoted.load_exposed_raw_training()
            enhance.assert_not_called()


if __name__ == "__main__":
    unittest.main()
