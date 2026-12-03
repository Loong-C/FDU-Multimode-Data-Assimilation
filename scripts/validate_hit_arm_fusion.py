"""Verify geometry invariants and the opt-in residual's evidence fallback."""

import unittest

import numpy as np
import torch

from badminton import hit_arm_fusion as arm


def fixture(n=5):
    player = np.array([[0., 0.], [20., 0.], [-10., 20.], [30., 20.],
                       [-30., 30.], [50., 30.]])
    points = np.broadcast_to(np.stack([player, player + [200, 250]]), (n, 2, 6, 2)).copy()
    pose = dict(xy=points, quality=np.ones((n, 2, 6)), height=np.full((n, 2), 100.))
    ball = np.broadcast_to([55., 35.], (n, 2)).copy()
    preds = {k: np.full(n, .6) for k in arm.HEADS}
    preds["eligible"] = np.ones(n, dtype=bool)
    return ball, pose, preds


class ArmFusionTests(unittest.TestCase):
    def test_geometry_translation_scale_and_reflection(self):
        ball, pose, _ = fixture()
        expected, gate = arm.arm_geometry(ball, pose)
        for flip in (1, -1):
            scale = np.array([flip * 2.3, 2.3])
            changed = dict(pose, xy=pose["xy"] * scale + [21, 81], height=pose["height"] * 2.3)
            actual, present = arm.arm_geometry(ball * scale + [21, 81], changed)
            np.testing.assert_allclose(actual, expected, atol=1e-6)
            np.testing.assert_array_equal(present, gate)

    def test_player_and_hand_order_do_not_encode_identity(self):
        ball, pose, _ = fixture()
        expected, _ = arm.arm_geometry(ball, pose)
        order = [1, 0, 3, 2, 5, 4]
        changed = dict(xy=pose["xy"][:, ::-1][:, :, order],
                       quality=pose["quality"][:, ::-1][:, :, order], height=pose["height"][:, ::-1])
        np.testing.assert_array_equal(arm.arm_geometry(ball, changed)[0], expected)

    def test_crop_does_not_change_same_frame_features(self):
        ball, pose, _ = fixture()
        expected, gate = arm.arm_geometry(ball, pose)
        actual, present = arm.arm_geometry(ball[2:3], {k: v[2:3] for k, v in pose.items()})
        np.testing.assert_array_equal(actual, expected[2:3])
        np.testing.assert_array_equal(present, gate[2:3])

    def test_confidence_is_gate_only_including_publisher_scores_above_one(self):
        ball, pose, _ = fixture()
        expected, _ = arm.arm_geometry(ball, pose)
        for q in (.51, 1.1):
            actual, gate = arm.arm_geometry(ball, dict(pose, quality=np.full((5, 2, 6), q)))
            np.testing.assert_array_equal(actual, expected)
            self.assertTrue(gate.all())

    def test_unreliable_nearest_arm_is_not_replaced_by_far_arm(self):
        ball, pose, _ = fixture()
        pose["quality"][:, 0, 5] = .49
        features, gate = arm.arm_geometry(ball, pose)
        self.assertFalse(gate.any())
        self.assertFalse(features.any())

    def test_missing_and_invalid_geometry_stays_finite_and_disabled(self):
        ball, pose, _ = fixture()
        ball[0] = np.nan
        pose["xy"][1, 1] = np.nan
        pose["height"][2, 0] = 0
        pose["quality"][3, 0, 5] = np.nan
        features, gate = arm.arm_geometry(ball, pose)
        self.assertTrue(np.isfinite(features).all())
        np.testing.assert_array_equal(gate, [False, False, False, False, True])
        self.assertFalse(features[:4].any())

    def test_identity_zero_strength_and_missing_evidence(self):
        ball, pose, preds = fixture()
        geo, gate = arm.arm_geometry(ball, pose)
        for mode in arm.MODES:
            net = arm.ArmResidual(mode)
            self.assertFalse(arm.residual_boost(preds, geo, gate, [net]).any())
            with torch.no_grad():
                net.layers[-1].bias.fill_(1.)
            gate[1] = False
            preds["eligible"][2] = False
            boost = arm.residual_boost(preds, geo, gate, [net], strength=.5)
            self.assertEqual(boost[1], 0)
            self.assertEqual(boost[2], 0)
            self.assertGreater(boost[0], 0)
            self.assertLessEqual(boost[0], 1)
            self.assertFalse(arm.residual_boost(preds, geo, gate, [net], strength=0).any())

    def test_geometry_free_control_cannot_read_geometry(self):
        ball, pose, preds = fixture()
        geo, _ = arm.arm_geometry(ball, pose)
        a = arm.fusion_inputs(preds, geo, mode="head_control")
        b = arm.fusion_inputs(preds, geo + 5, mode="head_control")
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (5, 4))

    def test_bad_shapes_and_modes_rejected(self):
        ball, pose, preds = fixture()
        with self.assertRaises(ValueError):
            arm.arm_geometry(ball[:-1], pose)
        with self.assertRaises(ValueError):
            arm.ArmResidual("unknown")
        geo, gate = arm.arm_geometry(ball, pose)
        with self.assertRaises(ValueError):
            arm.residual_boost(preds, geo, gate.astype(float), [arm.ArmResidual()])
        with self.assertRaises(ValueError):
            arm.residual_boost(preds, geo, gate, [arm.ArmResidual()], strength=-.1)


if __name__ == "__main__":
    unittest.main()
