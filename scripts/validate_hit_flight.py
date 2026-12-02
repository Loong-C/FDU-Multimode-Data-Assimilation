"""Synthetic controls for development-validated stationary-flight filtering."""
import unittest
from unittest.mock import patch

import numpy as np

from badminton.hit_flight import stationary_island_mask


def fixture(fps=30, scale=1.):
    t = np.arange(round(3 * fps)) / fps
    first = (t >= .2 - 1e-9) & (t <= .3 + 1e-9)
    middle = (t >= .7 - 1e-9) & (t <= .8 + 1e-9)
    last = (t >= 1.8 - 1e-9) & (t <= 1.9 + 1e-9)
    xy = np.full((len(t), 2), np.nan)
    xy[first] = np.column_stack((np.full(sum(first), 560.), 200 - 1800 * (t[first] - .2)))
    xy[middle] = [600, 400]
    xy[last] = np.column_stack((np.full(sum(last), 540.), 10 + 1200 * (t[last] - 1.8)))
    return t, xy * scale, np.ones(len(t), dtype=bool), (1280 * scale, 720 * scale), first, middle, last


class StationaryFlightTests(unittest.TestCase):
    def test_flight_gate_across_fps_scale_and_clock_origins(self):
        for fps in (25, 30, 60):
            for scale in (.5, 1., 2.):
                for scenario in ("island", "held", "low_net", "high_apex", "moving", "cut", "missing_left", "missing_right"):
                    t, xy, view, size, first, middle, last = fixture(fps, scale)
                    if scenario == "held": xy[first, 1] = 400 * scale
                    if scenario == "low_net": xy[first | last, 1] += 300 * scale
                    if scenario == "high_apex": xy[middle, 1] = 20 * scale
                    if scenario == "moving": xy[middle, 0] += 300 * (t[middle] - .7) * scale
                    if scenario == "cut": view[np.argmin(abs(t - .5))] = False
                    if scenario == "missing_left": xy[first] = np.nan
                    if scenario == "missing_right": xy[last] = np.nan
                    original = xy.copy()
                    for origin in (0., 10000.):
                        with self.subTest(fps=fps, scale=scale, scenario=scenario, origin=origin):
                            mask, _ = stationary_island_mask(t + origin, xy, size, main_view=view)
                            expected = middle if scenario == "island" else np.zeros(len(t), dtype=bool)
                            np.testing.assert_array_equal(mask, expected)
                            np.testing.assert_array_equal(xy, original)

    def test_recovered_neighbors_rejected_but_top_boundary_kept(self):
        t, raw, view, size, first, middle, _ = fixture()
        enhanced = raw.copy()
        neighbor = np.flatnonzero(middle)[0] - 1
        top = np.flatnonzero(first)[-1] + 1
        enhanced[neighbor] = [603, 402]
        enhanced[top] = [560, 17]
        mask, evidence = stationary_island_mask(t, raw, size, main_view=view, enhanced_xy=enhanced)
        self.assertTrue(mask[neighbor]); self.assertFalse(mask[top])
        self.assertEqual(evidence[0]["source_island_frames"], np.flatnonzero(middle).tolist())
        raw[middle] = np.nan
        mask, evidence = stationary_island_mask(t, raw, size, main_view=view, enhanced_xy=enhanced)
        self.assertFalse(mask.any()); self.assertEqual(evidence, [])

    def test_invalid_clock_or_shape_rejected(self):
        t, raw, view, size, *_ = fixture()
        with self.assertRaises(ValueError): stationary_island_mask(t[::-1], raw, size)
        with self.assertRaises(ValueError): stationary_island_mask(t, raw[:-1], size)
        with self.assertRaises(ValueError): stationary_island_mask(t, raw, size, main_view=view[:-1])
        with self.assertRaises(ValueError): stationary_island_mask(t, raw, (0, 720))

    def test_heatmap_recovery_cannot_refill_rejected_island(self):
        from badminton import hit_multimodal as visual
        t, raw, view, size, _, middle, _ = fixture()
        neighbor = np.flatnonzero(middle)[0] - 1
        heatmaps = np.zeros((len(t), visual.HM_H, visual.HM_W), dtype=np.float32)
        heatmaps[neighbor, 160, 240] = .4
        def unchanged_clean(times, xy, image_size, mask):
            return xy.copy(), np.zeros(len(times), dtype=bool)
        with patch.object(visual, "_load_heatmaps", return_value=heatmaps), patch.object(
                visual, "_clean_view_track", side_effect=unchanged_clean):
            original, _, was_recovered = visual.enhance_shuttle_from_heatmaps(
                t, raw, "synthetic", size, main_view=view, filter_stationary=False)
            clean, _, recovered, info = visual.enhance_shuttle_from_heatmaps(
                t, raw, "synthetic", size, main_view=view, return_filter_info=True)
            ungated, _, _, disabled = visual.enhance_shuttle_from_heatmaps(
                t, raw, "synthetic", size, return_filter_info=True)
        self.assertTrue(was_recovered[neighbor])
        self.assertTrue(np.isfinite(original[neighbor]).all())
        self.assertTrue(np.isnan(clean[neighbor]).all())
        self.assertFalse(recovered[neighbor])
        self.assertIn(int(neighbor), info["rejected_frames"])
        self.assertTrue(np.isfinite(ungated[middle]).all())
        self.assertFalse(disabled["enabled"])


if __name__ == "__main__":
    unittest.main()
