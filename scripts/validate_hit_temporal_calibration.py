"""Invariants for automatic candidates and source-clock temporal calibration."""
import unittest
import numpy as np
import torch
from badminton import hit_temporal_calibration as temporal, hit_rally_model as rally


def predictions(n):
    return dict(p_hit=np.linspace(.01,.8,n),p_serve=np.full(n,.1),p_bounce=np.full(n,.02),
                p_live=np.full(n,.9),eligible=np.ones(n,dtype=bool),offset_s=np.zeros(n),
                clean_seen=np.ones(n,dtype=bool))


POLICY=dict(bounce_weight=.4,live_weight=.35,serve_boost=.25)


class TemporalCalibrationTests(unittest.TestCase):
    def test_native_clock_sampling_and_absolute_origin(self):
        for fps in (25.,30.,60.):
            t=np.arange(int(fps*3))/fps;p=predictions(len(t))
            x,g,a=temporal.head_context(t,p)
            xx,gg,aa=temporal.head_context(t+1400,p)
            np.testing.assert_array_equal(x,xx);np.testing.assert_array_equal(g,gg)
            np.testing.assert_array_equal(a,aa)
            np.testing.assert_array_equal(a[:,4],np.arange(len(t)))
            self.assertEqual(x.dtype,np.float32)

    def test_camera_boundaries_prevent_leaking_heads(self):
        t=np.arange(100)/30;p=predictions(100);v=np.ones(100,dtype=bool);v[40:50]=False
        x,g,a=temporal.head_context(t,p,v)
        q={k:value.copy() for k,value in p.items()};q['p_hit'][50:]=.99
        xx,_,_=temporal.head_context(t,q,v)
        np.testing.assert_array_equal(x[:40],xx[:40])
        self.assertTrue((a[:40]<40).all());self.assertTrue((a[50:]>=50).all())
        self.assertFalse(g[40:50].any());self.assertFalse(x[40:50].any())

    def test_clock_gap_splits_context_and_candidates(self):
        t=np.r_[np.arange(10)/30, .7+np.arange(10)/30];p=predictions(20)
        p['eligible'][:10]=False
        _,g,a=temporal.head_context(t,p)
        self.assertFalse(g[:10].any());self.assertTrue((a[:10]<10).all())

    def test_candidate_extension_has_fixed_time_limit(self):
        t=np.arange(100)/30;p=predictions(100);p['eligible'][:]=False;p['eligible'][50]=True
        _,g,_=temporal.head_context(t,p)
        np.testing.assert_array_equal(np.flatnonzero(g),np.arange(26,75))
        p['eligible'][:]=False
        self.assertFalse(temporal.head_context(t,p)[1].any())

    def test_empty_input_and_no_camera_are_supported(self):
        x,g,a=temporal.head_context(np.array([]),predictions(0))
        self.assertEqual(x.shape,(0,36));self.assertEqual(a.shape,(0,9));self.assertFalse(g.any())
        x,g,a=temporal.head_context(np.arange(10)/30,predictions(10),np.zeros(10,dtype=bool))
        self.assertFalse(g.any());self.assertFalse(x.any())

    def test_zero_strength_preserves_original_scores_and_mask(self):
        t=np.arange(60)/30;p=predictions(60);p['eligible'][:10]=False
        x,g,_=temporal.head_context(t,p)
        for mode in temporal.MODES:
            network=temporal.TemporalCalibrator(mode)
            with torch.no_grad():network.layers[-1].bias.fill_(15)
            scores,out=temporal.calibrated_scores(p,x,g,[network],POLICY,strength=0)
            np.testing.assert_array_equal(scores,rally.composite_scores(p,**POLICY))
            np.testing.assert_array_equal(out['eligible'],p['eligible'])

    def test_unbounded_correction_can_score_new_candidate(self):
        t=np.arange(90)/30;p=predictions(90);p['eligible'][:30]=False
        x,g,_=temporal.head_context(t,p)
        free=temporal.TemporalCalibrator('temporal');bounded=temporal.TemporalCalibrator('temporal_bounded')
        for network in (free,bounded):
            with torch.no_grad():network.layers[-1].bias.fill_(9)
        s,out=temporal.calibrated_scores(p,x,g,[free],POLICY)
        b,_=temporal.calibrated_scores(p,x,g,[bounded],POLICY)
        self.assertTrue(out['eligible'][20]);self.assertGreater(s[20],.45);self.assertLess(b[20],.45)
        self.assertFalse(p['eligible'][20]);self.assertEqual(float(s[0]),0.)

    def test_current_control_cannot_read_neighbor_heads(self):
        torch.manual_seed(10);net=temporal.TemporalCalibrator('current')
        with torch.no_grad():net.layers[-1].weight.fill_(.1)
        x=torch.randn(12,36);y=x.clone();y[:,:16]+=100;y[:,20:]-=100
        torch.testing.assert_close(net(x),net(y),rtol=0,atol=0)

    def test_invalid_clocks_and_probabilities_rejected(self):
        p=predictions(20);t=np.arange(20)/30
        with self.assertRaises(ValueError):temporal.head_context(t[::-1],p)
        with self.assertRaises(ValueError):temporal.head_context(t,p,np.ones(20))
        p['p_hit'][3]=np.nan
        with self.assertRaises(ValueError):temporal.head_context(t,p)


if __name__=='__main__':unittest.main()
