"""Check source-clock sampling, information controls and zero-residual replay."""
import unittest
import numpy as np
import torch
from badminton import hit_ordered_context as ordered, hit_trajectory_fusion as fusion
from badminton import hit_temporal_calibration as context


def brute(t, view):
    result = np.full((len(t), len(ordered.OFFSETS_S)), -1, np.int32)
    ages = np.zeros(result.shape, np.float32)
    for i in np.flatnonzero(view):
        lo = hi = i
        while lo and view[lo-1] and t[lo]-t[lo-1] <= .050000001: lo -= 1
        while hi+1 < len(t) and view[hi+1] and t[hi+1]-t[hi] <= .050000001: hi += 1
        for k, offset in enumerate(ordered.OFFSETS_S):
            distances = [abs(t[j] - (t[i] + offset)) for j in range(lo, hi+1)]
            minimum = min(distances)
            j = next(j for j, d in zip(range(lo, hi+1), distances) if d <= minimum+1e-9)
            if abs(t[j] - (t[i]+offset)) <= .025000001:
                result[i, k] = j; ages[i, k] = (t[j]-t[i])/.8
    return result, ages


class OrderedContextTests(unittest.TestCase):
    def test_irregular_source_indices_match_independent_enumeration(self):
        rng = np.random.default_rng(101)
        t = np.r_[0., np.cumsum(rng.uniform(.021, .046, 179))]
        t[110:] += .4
        view = np.ones(len(t), bool); view[60:65] = False
        actual = ordered.source_indices(t, view); expected = brute(t, view)
        for a, e in zip(actual, expected): np.testing.assert_array_equal(a, e)
        shifted = ordered.source_indices(t+1260, view)
        np.testing.assert_array_equal(actual[0], shifted[0])
        np.testing.assert_allclose(actual[1], shifted[1], atol=1e-6)
        np.testing.assert_array_equal(actual[0][view, ordered.CENTER], np.flatnonzero(view))

    def test_native_rate_ties_camera_clock_boundaries_and_empty_inputs(self):
        for rate in (20, 25, 30, 60):
            t = np.arange(60)/rate; view = np.ones(60, bool); view[20] = False; t[40:] += 1
            for a,e in zip(ordered.source_indices(t,view),brute(t,view)): np.testing.assert_array_equal(a,e)
        t=np.array([0.,.05,.1]);ids,ages=ordered.source_indices(t)
        self.assertEqual(ids[1,ordered.CENTER],1)
        self.assertEqual(ordered.source_indices(np.array([]))[0].shape,(0,33))
        ids,ages=ordered.source_indices(t,np.zeros(3,bool))
        self.assertTrue((ids==-1).all());self.assertTrue((ages==0).all())

    def test_invalid_clocks_features_and_gates_are_rejected(self):
        for t,v in [(np.array([0.,0.]),None),(np.array([0.,np.nan]),None),
                    (np.arange(3)/30,np.ones(3)),(np.arange(3)/30,np.ones(2,bool))]:
            with self.assertRaises(ValueError):ordered.source_indices(t,v)
        p={k:np.full(3,.5) for k in context.HEADS};track=np.zeros((3,fusion.KINEMATIC_WIDTH));pose=np.ones((3,24));gate=np.ones(3,bool)
        for bad in (dict(p,p_hit=np.ones(3)*1.1),dict(p,p_live=np.ones(2))):
            with self.assertRaises(ValueError):ordered.frame_features(bad,track,pose,gate)
        with self.assertRaises(ValueError):ordered.frame_features(p,track,pose,gate.astype(float))

    def test_only_observed_pose_enters_frame_features_and_gather(self):
        p={k:np.full(4,.5) for k in context.HEADS};track=np.arange(4*fusion.KINEMATIC_WIDTH).reshape(4,-1).astype(np.float32)
        pose=np.arange(96).reshape(4,24).astype(np.float32);gate=np.array([True,False,True,False])
        frames=ordered.frame_features(p,track,pose,gate)
        np.testing.assert_array_equal(frames[:,-25:-1],pose*gate[:,None])
        np.testing.assert_array_equal(frames[:,-1],gate)
        ids=torch.tensor([[0,-1,2],[3,1,-1]]);ages=torch.tensor([[0.,0.,.1],[-.1,0.,0.]])
        sequence=ordered.gather_sequence(torch.from_numpy(frames),ids,ages)
        self.assertTrue(torch.equal(sequence[0,0,:ordered.FRAME_WIDTH],torch.from_numpy(frames[0])))
        self.assertTrue((sequence[ids<0]==0).all())
        self.assertTrue(torch.equal(sequence[:,:,-1],(ids>=0).float()))

    def test_capacity_zero_initialization_masking_and_information_controls(self):
        torch.manual_seed(51)
        x=torch.randn(5,fusion.INPUT_WIDTH);pose=torch.randn(5,24);gate=torch.arange(5)%2==0
        sequence=torch.randn(5,33,ordered.FRAME_WIDTH+2);sequence[:,:,-1]=1
        sequence[:,0]=0;sequence[0]=0
        sizes=[]
        for mode in ordered.MODES:
            torch.manual_seed(12);net=ordered.OrderedContextFusion(mode).eval()
            with torch.no_grad():net.base.trajectory[-1].bias.fill_(.3)
            self.assertTrue(torch.equal(net(x,pose,gate,sequence),net.base(x,pose,gate)))
            sizes.append(sum(p.numel() for p in net.parameters()))
            with torch.no_grad():net.output[-1].weight.fill_(.2);net.output[-1].bias.fill_(.1)
            self.assertEqual(float(net.sequence_residual(sequence)[0].detach()),0.)
            changed=sequence.clone()
            if mode=='current':
                changed[:,1,:ordered.FRAME_WIDTH]+=30
                self.assertTrue(torch.equal(net.sequence_residual(sequence),net.sequence_residual(changed)))
            elif mode=='mean':
                changed[:,[2,3],:ordered.FRAME_WIDTH]=changed[:,[3,2],:ordered.FRAME_WIDTH]
                torch.testing.assert_close(net.sequence_residual(sequence),net.sequence_residual(changed),rtol=1e-5,atol=1e-6)
            else:
                changed[:,[2,3],:ordered.FRAME_WIDTH]=changed[:,[3,2],:ordered.FRAME_WIDTH]
                self.assertFalse(torch.allclose(net.sequence_residual(sequence),net.sequence_residual(changed)))
                net.sequence_residual(sequence).sum().backward()
                self.assertGreater(float(net.encoder[0].weight.grad.abs().sum()),0)
        self.assertEqual(len(set(sizes)),1)

    def test_calibration_exact_warm_start_and_invalid_indices(self):
        rng=np.random.default_rng(99);n=31
        p={k:rng.uniform(.05,.95,n) for k in context.HEADS}
        p.update(eligible=np.ones(n,bool),clean_seen=np.ones(n,bool),offset_s=np.zeros(n))
        x=rng.normal(size=(n,fusion.INPUT_WIDTH)).astype(np.float32);pose=rng.normal(size=(n,24)).astype(np.float32)
        gate=rng.random(n)>.4;candidate=rng.random(n)>.3
        frames=ordered.frame_features(p,x[:,fusion.CONTEXT_WIDTH:],pose,gate);ids,ages=ordered.source_indices(np.arange(n)/30)
        policy=dict(bounce_weight=.4,live_weight=.35,serve_boost=.25)
        nets=[ordered.OrderedContextFusion('ordered') for _ in range(2)]
        with torch.no_grad():
            for net in nets:net.base.trajectory[-1].weight.normal_()
        expected=fusion.calibrated_scores(p,x,pose,gate,candidate,[net.base for net in nets],policy)
        for size in (7,512):
            actual=ordered.calibrated_scores(p,x,pose,gate,candidate,frames,ids,ages,nets,policy,batch_size=size)
            np.testing.assert_array_equal(actual[0],expected[0]);np.testing.assert_array_equal(actual[1]['eligible'],expected[1]['eligible'])
        bad=ids.copy();bad[0,0]=n
        with self.assertRaises(ValueError):ordered.calibrated_scores(p,x,pose,gate,candidate,frames,bad,ages,nets,policy)


if __name__=='__main__':unittest.main()
