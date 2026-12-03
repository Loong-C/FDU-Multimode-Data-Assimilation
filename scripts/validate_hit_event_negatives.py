"""Supervision, source-clock and projection checks for contact-neighborhood negatives."""
import unittest
import numpy as np
from scripts.hit_event_negatives import guarded_negative_bags


class GuardedNegativeTests(unittest.TestCase):
    def test_guard_on_native_clock_and_shift(self):
        for fps in (25,30,60):
            t=np.arange(80)/fps;r=np.array([20,50]);m=np.ones(80,bool);p=np.arange(80)
            bags=guarded_negative_bags(t,r,m,m,[],p)
            self.assertEqual(bags,guarded_negative_bags(t+1700,r,m,m,[],p))
            actual={f for b in bags for f in b}
            expected={i for i in range(80) if min(abs(t[i]-t[r]))>.1+1e-9}
            self.assertEqual(actual,expected)
            for b in bags:self.assertLess(t[b[-1]]-t[b[0]],.22+1e-9)

    def test_output_time_protection_and_positive_priority(self):
        t=np.arange(30)/30;m=np.ones(30,bool);p=np.arange(30)
        p[5]=15;p[15]=5
        positive=[dict(reference_frame=15,frames=[15])]
        actual={f for b in guarded_negative_bags(t,np.array([15]),m,m,positive,p) for f in b}
        self.assertNotIn(5,actual);self.assertNotIn(15,actual);self.assertIn(4,actual)

    def test_excluded_reference_still_protects_neighboring_candidates(self):
        t=np.arange(20)/30;c=np.ones(20,bool);m=c.copy();m[10]=False
        actual={f for b in guarded_negative_bags(t,np.array([10]),c,m,[],np.arange(20)) for f in b}
        self.assertFalse(actual.intersection(range(7,14)))

    def test_no_projection_across_unknown_or_large_clock_gap(self):
        t=np.arange(25)/30;t[17:]+=.5;c=np.ones(25,bool);m=c.copy();m[10]=False
        p=np.arange(25);p[9]=11;p[11]=9;p[16]=17;p[17]=16;p[3]=-1
        bags=guarded_negative_bags(t,np.array([],int),c,m,[],p)
        actual={f for b in bags for f in b}
        self.assertFalse(actual.intersection((3,9,10,11,16,17)))
        for b in bags:self.assertTrue((np.diff(b)==1).all());self.assertTrue((np.diff(t[b])<=.05).all())

    def test_reference_permutation_invalid_and_nonmonotone_projection_valid(self):
        t=np.arange(12)*.03;m=np.ones(12,bool);p=np.arange(12)[::-1].copy()
        bags=guarded_negative_bags(t,np.array([3,8]),m,m,[],p,guard_s=.04)
        actual={f for b in bags for f in b}
        self.assertEqual(actual,{i for i in range(12) if min(abs(t[p[i]]-t[[3,8]]))>.04+1e-9})
        with self.assertRaises(ValueError):guarded_negative_bags(t,np.array([8,3]),m,m,[],p)

    def test_empty_and_bad_inputs(self):
        self.assertEqual(guarded_negative_bags([],np.array([],int),np.array([],bool),np.array([],bool),[],np.array([],int)),[])
        t=np.arange(10)/30;m=np.ones(10,bool);r=np.array([5]);p=np.arange(10)
        for bags in ([dict(frames=[3,3])],[dict(frames=[-1])],[dict(frames=[1]),dict(frames=[1])]):
            with self.assertRaises(ValueError):guarded_negative_bags(t,r,m,m,bags,p)
        with self.assertRaises(ValueError):guarded_negative_bags(t,r,m,m,[],p.astype(float))
        for guard in (0,-1,np.inf,np.nan):
            with self.assertRaises(ValueError):guarded_negative_bags(t,r,m,m,[],p,guard_s=guard)


if __name__=='__main__':unittest.main()
