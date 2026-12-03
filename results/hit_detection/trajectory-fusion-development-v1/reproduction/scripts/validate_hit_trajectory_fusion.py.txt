"""Trajectory/pose separation and native-camera invariants for fusion experiments."""
import unittest
import numpy as np
import torch
from badminton import hit_trajectory_fusion as fusion, hit_kinematics as kin
from scripts.validate_hit_temporal_calibration import predictions,POLICY
from badminton import hit_temporal_calibration as context


def track(n=100,fps=30):
    t=np.arange(n)/fps
    xy=np.column_stack((200+80*t,200+20*t+12*t*t))
    norm=dict(center=np.zeros(kin.FEATURE_COUNT),scale=np.ones(kin.FEATURE_COUNT),pre_serve_window_s=.5)
    return t,xy,norm


class TrajectoryFusionTests(unittest.TestCase):
    def test_automatic_camera_cut_blocks_track_information(self):
        t,xy,norm=track();view=np.ones(100,dtype=bool);view[40:50]=False
        a,_=fusion.trajectory_features(t,xy,(1280,720),norm,view)
        xy[50:,0]+=500
        b,_=fusion.trajectory_features(t,xy,(1280,720),norm,view)
        np.testing.assert_array_equal(a[:40],b[:40]);self.assertFalse(a[40:50].any())

    def test_clock_gap_also_separates_kinematics(self):
        t,xy,norm=track();t[50:]+=.5
        a,_=fusion.trajectory_features(t,xy,(1280,720),norm)
        xy[50:,1]+=300
        b,_=fusion.trajectory_features(t,xy,(1280,720),norm)
        np.testing.assert_array_equal(a[:50],b[:50])

    def test_absolute_origin_and_native_rates(self):
        for fps in (25,30,60):
            t,xy,norm=track(100,fps)
            a,_=fusion.trajectory_features(t,xy,(1280,720),norm)
            b,_=fusion.trajectory_features(t+1000,xy,(1280,720),norm)
            np.testing.assert_array_equal(a,b)

    def test_extended_pre_serve_has_observed_trajectory_features(self):
        t,xy,norm=track();xy[:30]=np.nan
        encoded,raw=fusion.trajectory_features(t,xy,(1280,720),norm)
        self.assertTrue(np.isfinite(raw[5]).any());self.assertTrue(encoded[5,kin.FEATURE_COUNT:].any())
        self.assertTrue(np.isfinite(encoded).all())

    def test_empty_and_missing_trajectory_stay_finite(self):
        t,xy,norm=track();xy[:]=np.nan
        a,_=fusion.trajectory_features(t,xy,(1280,720),norm)
        self.assertFalse(a.any())
        a,_=fusion.trajectory_features(t[:0],xy[:0],(1280,720),norm)
        self.assertEqual(a.shape,(0,208))

    def test_absent_pose_branch_is_exactly_trajectory_path(self):
        torch.manual_seed(44);net=fusion.TrajectoryFusion('trajectory_arm')
        with torch.no_grad():net.arm[-1].bias.fill_(100.)
        x=torch.randn(12,fusion.INPUT_WIDTH);pose=torch.randn(12,24);gate=torch.zeros(12,dtype=torch.bool)
        torch.testing.assert_close(net(x,pose,gate),net.trajectory(x).squeeze(-1),atol=0,rtol=0)

    def test_gate_control_cannot_read_pose_values(self):
        torch.manual_seed(45);net=fusion.TrajectoryFusion('trajectory_gate_control')
        with torch.no_grad():net.arm[-1].weight.fill_(.2)
        x=torch.randn(12,fusion.INPUT_WIDTH);p=torch.randn(12,24);g=torch.ones(12,dtype=torch.bool)
        torch.testing.assert_close(net(x,p,g),net(x,p+500,g),atol=0,rtol=0)

    def test_pose_gradient_only_flows_on_gated_rows(self):
        torch.manual_seed(46);net=fusion.TrajectoryFusion('trajectory_arm')
        with torch.no_grad():net.arm[-1].weight.fill_(.2)
        x=torch.randn(12,fusion.INPUT_WIDTH);p=torch.randn(12,24,requires_grad=True)
        g=torch.arange(12)%2==0
        net(x,p,g).sum().backward()
        self.assertTrue((p.grad[g].abs().sum(dim=1)>0).all());self.assertFalse(p.grad[~g].any())

    def test_zero_strength_preserves_base_path(self):
        p=predictions(20);p['eligible'][:4]=False
        x=np.zeros((20,fusion.INPUT_WIDTH),np.float32);pose=np.zeros((20,24),np.float32)
        gate=np.zeros(20,dtype=bool);candidates=np.ones(20,dtype=bool)
        scores,out=fusion.calibrated_scores(p,x,pose,gate,candidates,[fusion.TrajectoryFusion()],POLICY,strength=0)
        np.testing.assert_array_equal(scores,context.base_logits(p,POLICY)[1])
        np.testing.assert_array_equal(out['eligible'],p['eligible'])

    def test_invalid_norm_and_geometry_rejected(self):
        t,xy,norm=track();norm['scale'][0]=0
        with self.assertRaises(ValueError):fusion.trajectory_features(t,xy,(1280,720),norm)
        with self.assertRaises(ValueError):fusion.combine_inputs(np.zeros((3,36)),np.zeros((3,208)),np.zeros((3,11)),np.zeros((3,12)))


if __name__=='__main__':unittest.main()
