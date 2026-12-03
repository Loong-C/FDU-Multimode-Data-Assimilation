"""Verify crop sampling and source-clock supervision at newly cut boundaries."""
import unittest
import numpy as np
from scripts import hit_arm_crop_training as crop
from scripts.train_hit_rally import build_sequence_targets


class ArmCropTrainingTests(unittest.TestCase):
    def test_reproducible_draws_stay_within_camera_runs(self):
        t=np.arange(300)/30;view=np.ones(300,dtype=bool);view[90:130]=False
        a,audit=crop.sample_windows(t,view,np.random.default_rng(9087))
        b,_=crop.sample_windows(t,view,np.random.default_rng(9087))
        self.assertEqual(a,b);self.assertEqual(len(a),32)
        self.assertEqual([r['run'] for r in audit],[[0,90],[130,300]])
        self.assertTrue(all(view[start:stop].all() for start,stop in a))

    def test_native_durations_and_time_origin_on_three_frame_rates(self):
        for fps in (25.,30.,60.):
            t=np.arange(int(6*fps))/fps;view=np.ones(len(t),dtype=bool)
            a,_=crop.sample_windows(t,view,np.random.default_rng(11))
            b,_=crop.sample_windows(t+1200,view,np.random.default_rng(11))
            self.assertEqual(a,b)
            for start,stop in a:self.assertTrue(.8-1e-9<=t[stop-1]-t[start]<=2.4+1e-9)

    def test_short_runs_are_not_redrawn_and_duplicates_retained(self):
        t=np.arange(21)/25;view=np.ones(21,dtype=bool)
        windows,audit=crop.sample_windows(t,view,np.random.default_rng(9))
        self.assertEqual(windows,[(0,21)]*16)
        windows,audit=crop.sample_windows(t[:-1],view[:-1],np.random.default_rng(9))
        self.assertEqual(windows,[]);self.assertEqual(audit[0]['reason'],'shorter_than_minimum')

    def test_outside_contact_does_not_supply_boundary_soft_target(self):
        t=np.arange(60)/30;refs=np.array([9,40])
        target,info=crop.crop_targets(t,refs,np.ones(20,dtype=bool),10,30)
        self.assertFalse(target.any());self.assertEqual(info['discarded_outside_reference_frames'],[9,40])
        # Merely slicing a full-source target would incorrectly leave a peak.
        old=build_sequence_targets(t,t[refs+1],[])[:,0]
        self.assertEqual(float(old[10]),1.)

    def test_in_crop_visual_to_departure_on_original_clock(self):
        t=240+np.arange(80)/25;seen=np.ones(30,dtype=bool)
        target,info=crop.crop_targets(t,np.array([20,29,45,60]),seen,20,50)
        self.assertEqual(info['source_departure_frames'],[21,30,46])
        self.assertEqual(info['noninvertible_visual_frames'],[])
        np.testing.assert_array_equal(target,build_sequence_targets(t[20:50],t[[21,30,46]],[])[:,0])

    def test_missing_and_right_edge_conversion_is_explicit(self):
        t=np.arange(20)/30;seen=np.ones(10,dtype=bool);seen[3:5]=False
        target,info=crop.crop_targets(t,np.array([8,14]),seen,5,15)
        self.assertEqual(info['source_departure_frames'],[8,14])
        self.assertEqual(info['noninvertible_visual_frames'],[14])
        self.assertEqual(float(target[3]),1.);self.assertEqual(float(target[-1]),1.)

    def test_invalid_source_or_sampling_parameters_rejected(self):
        t=np.arange(30)/30;view=np.ones(30,dtype=bool)
        with self.assertRaises(ValueError):crop.sample_windows(t,view,np.random.default_rng(1),count=-1)
        with self.assertRaises(ValueError):crop.sample_windows(t,view.astype(int),np.random.default_rng(1))
        with self.assertRaises(ValueError):crop.crop_targets(t,np.array([31]),view,0,30)
        with self.assertRaises(ValueError):crop.crop_targets(t,np.array([2,2]),view,0,30)


if __name__=='__main__':unittest.main()
