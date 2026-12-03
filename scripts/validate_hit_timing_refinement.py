"""Supervision, fixed event identity and native-frame limits for timing refinement."""
import unittest
import numpy as np
import torch
from badminton import hit_timing_refinement as timing, hit_rally_model as rally
from scripts.hit_timing_training import timing_targets
from scripts.validate_hit_temporal_calibration import predictions


def event(frame,peak=None,source=None):
    peak=frame if peak is None else peak
    e=dict(frame=frame,time_s=frame/30,peak_frame=peak,peak_time_s=peak/30,score=.7)
    if source:e['source']=source
    return e


class TimingRefinementTests(unittest.TestCase):
    def test_native_targets_and_absolute_origin(self):
        for fps in (25,30,60):
            t=np.arange(90)/fps;g=np.ones(90,dtype=bool)
            a=timing_targets(t,np.array([25,60]),g,g)
            b=timing_targets(t+1500,np.array([25,60]),g,g)
            for key in a:np.testing.assert_array_equal(a[key],b[key])
            self.assertEqual(float(a['target_offset_s'][25]),0.)

    def test_original_uncertainty_mask_is_preserved(self):
        t=np.arange(60)/30;c=np.ones(60,dtype=bool);m=c.copy();m[20:25]=False
        out=timing_targets(t,np.array([22]),c,m)
        self.assertFalse(out['timing_mask'][20:25].any());self.assertFalse(out['timing_weight'][20:25].any())

    def test_targets_do_not_borrow_across_candidate_runs(self):
        t=np.arange(60)/30;c=np.ones(60,dtype=bool);c[30]=False
        out=timing_targets(t,np.array([31]),c,np.ones(60,dtype=bool))
        self.assertFalse(out['timing_mask'][:31].any())

    def test_targets_are_clamped_to_two_native_frames(self):
        t=np.arange(60)/30;c=np.ones(60,dtype=bool)
        out=timing_targets(t,np.array([30]),c,c)
        self.assertAlmostEqual(float(out['target_offset_s'][26]),2/30,places=7)
        self.assertAlmostEqual(float(out['target_offset_s'][34]),-2/30,places=7)
        self.assertEqual(out['assigned_reference_frame'][26],30)
        self.assertFalse(out['timing_mask'][24])

    def test_nearest_target_ties_choose_earlier_reference(self):
        t=np.arange(20)/30;c=np.ones(20,dtype=bool)
        out=timing_targets(t,np.array([6,10]),c,c)
        self.assertEqual(out['assigned_reference_frame'][8],6)

    def test_no_reference_has_no_timing_supervision(self):
        t=np.arange(30)/30;c=np.ones(30,dtype=bool)
        out=timing_targets(t,np.array([],dtype=int),c,c)
        self.assertFalse(out['timing_mask'].any());self.assertTrue((out['assigned_reference_frame']==-1).all())

    def test_zero_strength_preserves_all_prediction_arrays(self):
        p=predictions(30);x=np.zeros((30,timing.INPUT_WIDTH),np.float32);pose=np.zeros((30,24),np.float32);g=np.zeros(30,dtype=bool)
        for mode in timing.MODES:
            out=timing.corrected_offsets(p,x,pose,g,[timing.TimingRefiner(mode)],offset_gain=.7,strength=0)
            for key in p:self.assertIs(out[key],p[key])

    def test_correction_only_changes_offsets_and_decoder_keeps_peak(self):
        p=predictions(30);x=np.zeros((30,timing.INPUT_WIDTH),np.float32);pose=np.zeros((30,24),np.float32);g=np.zeros(30,dtype=bool)
        net=timing.TimingRefiner('trajectory')
        with torch.no_grad():net.trajectory[-1].bias.fill_(10)
        out=timing.corrected_offsets(p,x,pose,g,[net],offset_gain=.7)
        for key in p:
            if key!='offset_s':self.assertIs(out[key],p[key])
        score=np.zeros(30);score[15]=.9
        events=rally.decode_events(np.arange(30)/30,score,out,score_cutoff=.45,offset_gain=.7)
        self.assertEqual(events[0]['peak_frame'],15);self.assertEqual(events[0]['frame'],17)
        self.assertFalse(p['offset_s'].any())

    def test_context_control_cannot_read_trajectory_or_pose(self):
        torch.manual_seed(4);net=timing.TimingRefiner('context')
        with torch.no_grad():net.trajectory[-1].weight.fill_(.1)
        x=torch.randn(8,timing.INPUT_WIDTH);y=x.clone();y[:,36:-1]+=100
        pose=torch.randn(8,24);g=torch.ones(8,dtype=torch.bool)
        torch.testing.assert_close(net(x,pose,g),net(y,pose+100,g),rtol=0,atol=0)

    def test_frozen_wrist_additions_and_scores_are_preserved(self):
        original=[event(5),event(15,source='wrist_flight'),event(25)]
        refined=[event(6,peak=5),event(24,peak=25)]
        result,fallback=timing.merge_frozen_rescues(original,refined)
        self.assertFalse(fallback);self.assertEqual(result[1],original[1]);self.assertEqual(len(result),3)

    def test_collision_falls_back_without_dropping_events(self):
        original=[event(5),event(15,source='wrist_flight'),event(25)]
        result,fallback=timing.merge_frozen_rescues(original,[event(15,peak=5),event(25)])
        self.assertTrue(fallback);self.assertEqual(result,original)
        with self.assertRaises(ValueError):timing.merge_frozen_rescues(original,[event(6,peak=4),event(25)])

    def test_invalid_gain_and_reference_order_are_rejected(self):
        with self.assertRaises(ValueError):timing.timing_inputs(np.zeros((5,244)),np.zeros(5),0)
        with self.assertRaises(ValueError):timing_targets(np.arange(20)/30,np.array([10,5]),np.ones(20,dtype=bool),np.ones(20,dtype=bool))


if __name__=='__main__':unittest.main()
