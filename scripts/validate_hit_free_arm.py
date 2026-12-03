"""Native-clock, per-arm isolation and pooled-control checks without ball inputs."""
import unittest
import numpy as np
import torch
from badminton import hit_free_arm as free
from scripts.validate_hit_arm_motion import moving


class FreeArmTests(unittest.TestCase):
    def test_known_motion_at_native_rates(self):
        for fps in (25,30,60):
            t,_,p,_=moving(fps)
            f,g,_=free.arm_features(t,p)
            self.assertTrue(g[0,1])
            self.assertAlmostEqual(float(f[0,1,free.STATIC_WIDTH+2]),.1,places=6)
            self.assertAlmostEqual(float(f[0,1,free.STATIC_WIDTH+4]),.1,places=6)
            self.assertAlmostEqual(float(f[0,1,free.STATIC_WIDTH+6]),0.,places=6)

    def test_translation_scale_and_reflection(self):
        t,_,p,_=moving();expected,g,_=free.arm_features(t,p)
        movement=np.column_stack((100*t**2,40*t))
        for flip in (-1,1):
            scale=np.array([2.3*flip,2.3])
            changed=dict(p,xy=(p['xy']+movement[:,None,None])*scale+[12,72],height=p['height']*2.3)
            actual,gate,_=free.arm_features(t,changed)
            np.testing.assert_allclose(actual,expected,atol=1e-6)
            np.testing.assert_array_equal(gate,g)

    def test_player_hand_permutation_and_pooled_inference(self):
        t,_,p,_=moving();f,g,_=free.arm_features(t,p)
        order=[1,0,3,2,5,4]
        changed=dict(xy=p['xy'][:,::-1][:,:,order],quality=p['quality'][:,::-1][:,:,order],height=p['height'][:,::-1])
        swapped,gate,_=free.arm_features(t,changed)
        np.testing.assert_array_equal(swapped,f[:,[3,2,1,0]])
        head=torch.randn(len(t),free.HEAD_WIDTH)
        for mode in free.MODES:
            torch.manual_seed(3);net=free.FreeArmResidual(mode)
            with torch.no_grad():net.layers[-1].weight.fill_(.1)
            a=net(head,torch.from_numpy(f),torch.from_numpy(g))
            b=net(head,torch.from_numpy(swapped),torch.from_numpy(gate))
            torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_partial_missing_arms_do_not_disable_other_arms(self):
        t,_,p,_=moving();expected,g,_=free.arm_features(t,p)
        p['xy'][:,1]=np.nan;p['quality'][2,0,5]=.1
        f,gate,_=free.arm_features(t,p)
        self.assertFalse(gate[:,2:].any());self.assertFalse(gate[:3,1].any())
        self.assertTrue(gate[0,0]);self.assertTrue(gate[3,1])
        np.testing.assert_array_equal(f[gate],expected[gate])
        self.assertFalse(f[~gate].any())

    def test_quality_is_gate_only_and_interior_sample_counts(self):
        t,_,p,_=moving();expected,g,_=free.arm_features(t,p)
        for q in (.51,1.2):
            f,gate,_=free.arm_features(t,dict(p,quality=np.full_like(p['quality'],q)))
            np.testing.assert_array_equal(f,expected);np.testing.assert_array_equal(gate,g)
        p['quality'][1,0,0]=.2
        _,gate,_=free.arm_features(t,p)
        self.assertFalse(gate[0,0]);self.assertTrue(gate[0,1])

    def test_camera_clock_and_right_edge_gates(self):
        t,_,p,_=moving();view=np.ones(len(t),dtype=bool);view[2]=False
        _,g,_=free.arm_features(t,p,view)
        self.assertFalse(g[:3].any());self.assertTrue(g[3].all());self.assertFalse(g[-2:].any())
        t[2:]+=.04
        _,g,_=free.arm_features(t,p)
        self.assertFalse(g[:2].any());self.assertTrue(g[2].all())

    def test_crop_and_absolute_clock_shift(self):
        t,_,p,_=moving();expected,g,a=free.arm_features(t,p)
        f,gate,anchors=free.arm_features(t[2:]+1500,{k:v[2:] for k,v in p.items()})
        np.testing.assert_allclose(f,expected[2:],atol=1e-6)
        np.testing.assert_array_equal(gate,g[2:]);np.testing.assert_array_equal(anchors,a[2:]-2)

    def test_future_height_changes_are_not_arm_velocity(self):
        t,_,p,_=moving();p['xy'][:,0,5]=p['xy'][0,0,5];p['height'][1:]*=2
        f,g,_=free.arm_features(t,p)
        self.assertTrue(g[0].all());np.testing.assert_array_equal(f[0,:,free.STATIC_WIDTH:],0)

    def test_control_feature_exclusions_are_real(self):
        head=torch.randn(8,free.HEAD_WIDTH);arms=torch.randn(8,4,free.FEATURE_WIDTH);g=torch.ones(8,4,dtype=torch.bool)
        for mode in ('static','head_control'):
            torch.manual_seed(7);net=free.FreeArmResidual(mode)
            with torch.no_grad():net.layers[-1].weight.fill_(.1)
            changed=arms.clone();changed[:,:,free.STATIC_WIDTH if mode=='static' else 0:]+=4
            torch.testing.assert_close(net(head,arms,g),net(head,changed,g),atol=0,rtol=0)

    def test_zero_exact_and_candidate_and_evidence_fallbacks(self):
        t,_,p,_=moving();f,g,_=free.arm_features(t,p)
        base=np.linspace(0,1,len(t));head=np.ones((len(t),free.HEAD_WIDTH),np.float32);c=np.ones(len(t),dtype=bool);c[0]=False
        for mode in free.MODES:
            net=free.FreeArmResidual(mode)
            np.testing.assert_array_equal(free.refine_scores(base,head,f,g,c,[net]),base)
            with torch.no_grad():net.layers[-1].bias.fill_(1.)
            np.testing.assert_array_equal(free.refine_scores(base,head,f,g,c,[net],strength=0),base)
            changed=free.refine_scores(base,head,f,g,c,[net])
            mask=c&g.any(axis=1)
            np.testing.assert_array_equal(changed[~mask],base[~mask]);self.assertTrue((changed[mask]>base[mask]).all())

    def test_empty_gate_has_zero_gradients_and_ignores_invalid_arms(self):
        net=free.FreeArmResidual();head=torch.zeros(3,free.HEAD_WIDTH);arms=torch.zeros(3,4,free.FEATURE_WIDTH)
        gate=torch.zeros(3,4,dtype=torch.bool)
        value=net(head,arms,gate);value.sum().backward()
        self.assertTrue((value==0).all());self.assertTrue((net.layers[-1].weight.grad==0).all())
        gate[:,0]=True
        with torch.no_grad():net.layers[-1].weight.fill_(.1)
        expected=net(head,arms,gate);arms[:,1:]=100
        torch.testing.assert_close(expected,net(head,arms,gate),atol=0,rtol=0)

    def test_bad_shapes_and_nonfinite_parameters_rejected(self):
        t,_,p,_=moving()
        with self.assertRaises(ValueError):free.arm_features(t,p,np.ones(len(t)))
        bad=t.copy();bad[1]=bad[0]
        with self.assertRaises(ValueError):free.arm_features(bad,p)
        f,g,_=free.arm_features(t,p);head=np.zeros((len(t),free.HEAD_WIDTH),np.float32);net=free.FreeArmResidual()
        with torch.no_grad():net.layers[-1].bias.fill_(float('nan'))
        with self.assertRaises(ValueError):free.refine_scores(np.ones(len(t))*.5,head,f,g,np.ones(len(t),dtype=bool),[net])


if __name__=='__main__':unittest.main()
