"""Verify source-clock forward motion, cut exclusion and shared control inputs."""
import unittest
import numpy as np
import torch
from badminton import hit_arm_motion as motion
from scripts.validate_hit_arm_fusion import fixture


def moving(fps=30., n=12):
    ball, pose, preds = fixture(n)
    times = np.arange(n) / fps
    # A known shoulder-relative right-forearm velocity: 1 body height / s.
    pose['xy'][:, 0, 5, 0] += 100 * times
    return times, ball, pose, preds


class ArmMotionTests(unittest.TestCase):
    def test_known_velocity_on_25_30_and_60_fps_source_clocks(self):
        for fps in (25., 30., 60.):
            times, ball, pose, _ = moving(fps)
            _, features, gate, _ = motion.forward_motion(times, ball, pose)
            self.assertTrue(gate[0])
            self.assertAlmostEqual(float(features[0, 2]), .1, places=6)
            self.assertAlmostEqual(float(features[0, 4]), .1, places=6)
            self.assertAlmostEqual(float(features[0, 6]), 0., places=6)

    def test_player_translation_is_not_arm_motion(self):
        times, ball, pose, _ = moving()
        expected = motion.forward_motion(times, ball, pose)
        movement = np.column_stack((100 * times**2, 40 * times))
        shifted = dict(pose, xy=pose['xy'] + movement[:, None, None])
        actual = motion.forward_motion(times, ball + movement, shifted)
        np.testing.assert_allclose(actual[1], expected[1], atol=1e-6)
        np.testing.assert_array_equal(actual[2], expected[2])

    def test_no_camera_cut_or_unreliable_interior_sample_is_crossed(self):
        times, ball, pose, _ = moving()
        view = np.ones(len(times), dtype=bool)
        view[2] = False
        _, _, gate, _ = motion.forward_motion(times, ball, pose, view)
        self.assertFalse(gate[:3].any())
        self.assertTrue(gate[3])
        pose['quality'][2, 0, 5] = .1
        _, _, unreliable, _ = motion.forward_motion(times, ball, pose)
        self.assertFalse(unreliable[:3].any())
        self.assertTrue(unreliable[3])

    def test_clock_gaps_and_short_forward_context_disable_correction(self):
        times, ball, pose, _ = moving()
        times[2:] += .04  # interior transition is 73 ms
        _, _, gate, _ = motion.forward_motion(times, ball, pose)
        self.assertFalse(gate[:2].any())
        self.assertFalse(gate[-2:].any())
        self.assertTrue(gate[2])

    def test_crop_and_absolute_clock_origin_do_not_expose_left_edge(self):
        times, ball, pose, _ = moving()
        expected = motion.forward_motion(times, ball, pose)
        cropped = motion.forward_motion(times[2:] + 1200, ball[2:], {k:v[2:] for k,v in pose.items()})
        np.testing.assert_allclose(cropped[1], expected[1][2:], atol=1e-6)
        np.testing.assert_array_equal(cropped[2], expected[2][2:])
        np.testing.assert_array_equal(cropped[3], expected[3][2:] - 2)

    def test_future_heights_do_not_create_spurious_velocity(self):
        times, ball, pose, _ = moving()
        pose['xy'][:,0,5] = pose['xy'][0,0,5]
        pose['height'][1:,0] *= 1.5
        _, features, gate, _ = motion.forward_motion(times, ball, pose)
        self.assertTrue(gate[0])
        np.testing.assert_array_equal(features[0], np.zeros(12))

    def test_controls_share_forward_heads_but_cannot_read_excluded_modalities(self):
        times, ball, pose, preds = moving()
        geo, moving_features, gate, anchors = motion.forward_motion(times, ball, pose)
        full = motion.encode_inputs(preds, geo, moving_features, anchors)
        static = motion.encode_inputs(preds, geo, moving_features, anchors, mode='static_geometry')
        head = motion.encode_inputs(preds, geo, moving_features, anchors, mode='head_context_control')
        np.testing.assert_array_equal(full[:,:24], static)
        np.testing.assert_array_equal(full[:,:12], head)
        changed = motion.encode_inputs(preds, geo+2, moving_features+3, anchors, mode='head_context_control')
        np.testing.assert_array_equal(head, changed)
        for mode in motion.MODES:
            net = motion.MotionResidual(mode)
            self.assertFalse(motion.residual_boost(preds,geo,moving_features,gate,anchors,[net]).any())
            with torch.no_grad():net.layers[-1].bias.fill_(1.)
            boost = motion.residual_boost(preds,geo,moving_features,gate,anchors,[net])
            self.assertFalse(boost[~gate].any())
            self.assertTrue((boost[gate]>0).all())

    def test_duplicate_clock_and_nonboolean_view_rejected(self):
        times, ball, pose, _ = moving()
        with self.assertRaises(ValueError):motion.forward_motion(times,ball,pose,np.ones(len(times)))
        times[1] = times[0]
        with self.assertRaises(ValueError):motion.forward_motion(times,ball,pose)


if __name__=='__main__':unittest.main()
