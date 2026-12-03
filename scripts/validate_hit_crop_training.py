"""Verify crop domain supervision, unknown support and label-free sampling."""
import unittest
import numpy as np
from scripts.hit_crop_event_training import crop_event_groups,sample_crop_windows


class CropTrainingTests(unittest.TestCase):
    def test_visual_projection_owns_contact_not_input_frame(self):
        t=np.arange(15)*.04;p=np.maximum(0,np.arange(15)-1);c=np.ones(15,bool)
        r=crop_event_groups(t,c,p,np.array([5]))
        self.assertEqual(r['positive'],[dict(reference_frame=5,frames=[5,6,7])])
        self.assertFalse(set(range(4,9))&{f for b in r['negative'] for f in b})

    def test_no_in_crop_contacts_means_no_positive_follow_through(self):
        t=8+np.arange(15)*.04;c=np.ones(15,bool);p=np.arange(15)
        r=crop_event_groups(t,c,p,np.array([],int))
        self.assertEqual(r['positive'],[])
        self.assertEqual(sorted(f for b in r['negative'] for f in b),list(range(15)))
        with self.assertRaises(ValueError):crop_event_groups(t,c,p,np.array([-1]))
        with self.assertRaises(ValueError):crop_event_groups(t,c,p,np.array([15]))

    def test_equal_distance_earlier_reference_and_no_overlap(self):
        t=np.arange(9)*.02;r=crop_event_groups(t,np.ones(9,bool),np.arange(9),np.array([3,5]))
        self.assertIn(4,r['positive'][0]['frames']);self.assertNotIn(4,r['positive'][1]['frames'])
        self.assertFalse(set(r['positive'][0]['frames'])&set(r['positive'][1]['frames']))

    def test_unsupported_reference_stays_explicit(self):
        t=np.arange(20)*.04;c=np.ones(20,bool);c[5:15]=False;p=np.where(c,np.arange(20),-1)
        r=crop_event_groups(t,c,p,np.array([10]));self.assertEqual(r['unrepresented_references'],[10])
        self.assertTrue(all(c[f] and p[f]>=0 for b in r['negative'] for f in b))

    def test_negative_groups_do_not_cross_gaps_or_span_limit(self):
        t=np.r_[np.arange(8)*.04,1+np.arange(8)*.04];c=np.ones(16,bool);c[3]=False
        r=crop_event_groups(t,c,np.arange(16),np.array([],int))
        for bag in r['negative']:
            self.assertTrue(np.all(np.diff(bag)==1));self.assertTrue(np.all(np.diff(t[bag])<=.05))
            self.assertLessEqual(t[bag[-1]]-t[bag[0]],.220000001)

    def test_clock_origin_does_not_change_membership(self):
        t=np.arange(30)/30;c=np.ones(30,bool);p=np.arange(30);refs=np.array([6,16,27])
        self.assertEqual(crop_event_groups(t,c,p,refs),crop_event_groups(t+3700,c,p,refs))

    def test_sampling_respects_automatic_domains_and_exclusions(self):
        t=np.arange(50)*.04;view=np.ones(50,bool);view[20:25]=False
        excluded={(0,10),(25,35)}
        a=sample_crop_windows(t,view,[10,15],100,np.random.default_rng(9271),excluded=excluded)
        b=sample_crop_windows(t,view,[10,15],100,np.random.default_rng(9271),excluded=excluded)
        self.assertEqual(a,b);self.assertEqual(len(a),len(set(a)));self.assertTrue(a)
        self.assertFalse(set(a)&excluded);self.assertTrue(all(view[l:r].all() for l,r in a))
        with self.assertRaises(ValueError):sample_crop_windows(t,view,[10,10],8,np.random.default_rng(1))

    def test_invalid_supervision_rejected(self):
        t=np.arange(10)*.04;c=np.ones(10,bool);p=np.arange(10)
        for refs in (np.array([5,3]),np.array([3,3]),np.array([2.5])):
            with self.assertRaises(ValueError):crop_event_groups(t,c,p,refs)
        with self.assertRaises(ValueError):crop_event_groups(t,c,p,np.array([3]),negative_guard_s=.01)


if __name__=='__main__':unittest.main()
