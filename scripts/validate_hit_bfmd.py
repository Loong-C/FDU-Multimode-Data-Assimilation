"""Synthetic continuous-clock checks; never loads held-out BFMD match data."""

import unittest
from unittest.mock import patch

import numpy as np

from scripts import evaluate_hit_bfmd as evaluation


class FullMatchScoringTests(unittest.TestCase):
    def test_windows_only_affect_scoring_and_outside_predictions_are_retained(self):
        match = dict(match="synthetic", fps=25, source_start_frame=200,
                     xy_px=np.ones((30, 2)), image_size=(640, 360),
                     rallies=[dict(id="synthetic/0", source_start_frame=210,
                                   source_end_frame_exclusive=220,
                                   source_hit_frames=np.array([210, 217]))])
        def detector(times, xy, image_size, *, model):
            np.testing.assert_array_equal(times, np.arange(200, 230) / 25)
            self.assertEqual(xy.shape, (30, 2))
            return [dict(frame=f, time_s=float(times[f])) for f in (1, 9, 17)]
        result = evaluation.score_match(match, {}, detector=detector)
        self.assertEqual(result["detections_outside"], 2)
        self.assertEqual(result["metrics"]["100ms"]["tp"], 1)
        self.assertEqual(result["metrics"]["100ms"]["fn"], 1)
        global_score = result["global_with_outside"]["100ms"]
        self.assertEqual((global_score["tp"], global_score["fp"], global_score["fn"]), (2, 1, 0))

    def test_model_family_dispatch_does_not_change_departure_timing(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            np.savez(path, version=evaluation.hit_rally_model.MODEL_VERSION)
            with patch.object(evaluation.hit_rally_model, "load_model", return_value={}) as loader:
                _, detector, family = evaluation.load_detector(path, "cpu")
            loader.assert_called_once_with(path, device="cpu")
            self.assertIs(detector, evaluation.hit_rally_model.detect)
            self.assertEqual(family, "RallyHitNet")


if __name__ == "__main__":
    unittest.main()
