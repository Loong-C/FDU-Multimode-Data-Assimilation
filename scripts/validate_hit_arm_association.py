"""Completed trajectory semantics, arm association and matched-control checks."""
import unittest
import numpy as np
import torch
from badminton import hit_arm_association as association, hit_free_arm as free, hit_kinematics as kin
from scripts.validate_hit_arm_motion import moving


def example():
    t,ball,pose,_=moving(n=30)
    raw=np.zeros((len(t),kin.FEATURE_COUNT),np.float32)
    raw[:,0]=1;raw[:,10:12]=ball/[1280,720]
    return t,ball,pose,raw


class ArmAssociationTests(unittest.TestCase):
    def test_known_relative_geometry_and_racket_extension(self):
        t,ball,p,raw=example();f,g,_=association.association_features(t,p,raw,(1280,720))
        self.assertTrue(g[0,1])
        # Right shoulder (20,0), wrist (50,30), ball (55,35), height 100.
        np.testing.assert_allclose(f[0,1,18:22],[.35,.35,.05,.05],atol=1e-6)
        self.assertAlmostEqual(float(f[0,1,22]),np.sqrt(.005),places=6)
        expected=np.linalg.norm(np.array([.05,.05])-np.dot([.05,.05],[.3,.15])/.1125*np.array([.3,.15]))
        self.assertAlmostEqual(float(f[0,1,23]),expected,places=6)
        np.testing.assert_array_equal(f[0,1,24:],[1,0,0])

    def test_real_native_completion_preserves_missing_observation_status(self):
        t,ball,p,_=example();ball+=np.column_stack((60*t,np.zeros(len(t))))
        ball[:5]=np.nan;ball[12:15]=np.nan
        raw,_,_=kin.kinematic_features(t,ball,(1280,720))
        f,g,_=association.association_features(t,p,raw,(1280,720))
        self.assertTrue(g[0].all());self.assertTrue(g[13].all())
        self.assertEqual(f[0,1,24],0);self.assertEqual(f[13,1,24],0)
        self.assertGreater(f[0,1,26],0);self.assertGreater(f[13,1,25],0);self.assertGreater(f[13,1,26],0)
        np.testing.assert_allclose(raw[0,10:12]*[1280,720],[55,35],atol=2e-5)
        np.testing.assert_allclose(raw[13,10:12]*[1280,720],[55+60*t[13],35],atol=2e-5)

    def test_missing_trajectory_disables_shared_gate_without_fabricated_geometry(self):
        t,_,p,raw=example();raw[4]=np.nan
        f,g,_=association.association_features(t,p,raw,(1280,720))
        self.assertFalse(g[4].any());self.assertFalse(f[4].any());self.assertTrue(g[5].all())

    def test_scale_translation_reflection(self):
        t,ball,p,raw=example();expected,g,_=association.association_features(t,p,raw,(1280,720))
        for flip in (1,-1):
            scale=np.array([2.3*flip,2.3]);shift=np.array([300,100])
            changed=dict(p,xy=p['xy']*scale+shift,height=p['height']*2.3)
            values=raw.copy();values[:,10:12]=(ball*scale+shift)/[1280,720]
            f,gate,_=association.association_features(t,changed,values,(1280,720))
            np.testing.assert_allclose(f,expected,atol=2e-6);np.testing.assert_array_equal(gate,g)

    def test_no_forced_nearest_wrist_and_independent_missing_person(self):
        t,_,p,raw=example();p['xy'][:,1]=np.nan;p['quality'][0,0,5]=.1
        f,g,_=association.association_features(t,p,raw,(1280,720))
        self.assertTrue(g[0,0]);self.assertFalse(g[0,1]);self.assertFalse(g[:,2:].any())
        self.assertTrue(np.isfinite(f).all())

    def test_player_and_hand_permutation_of_pooled_scores(self):
        t,_,p,raw=example();f,g,_=association.association_features(t,p,raw,(1280,720))
        order=[1,0,3,2,5,4]
        swapped=dict(xy=p['xy'][:,::-1][:,:,order],quality=p['quality'][:,::-1][:,:,order],height=p['height'][:,::-1])
        ff,gg,_=association.association_features(t,swapped,raw,(1280,720))
        np.testing.assert_array_equal(ff,f[:,[3,2,1,0]])
        head=torch.randn(len(t),association.HEAD_WIDTH)
        for mode in association.MODES:
            net=association.AssociationResidual(mode)
            with torch.no_grad():net.layers[-1].weight.fill_(.1)
            torch.testing.assert_close(net(head,torch.from_numpy(f),torch.from_numpy(g)),net(head,torch.from_numpy(ff),torch.from_numpy(gg)),atol=1e-7,rtol=1e-6)

    def test_excluded_modalities_cannot_enter_controls(self):
        head=torch.randn(8,association.HEAD_WIDTH);features=torch.randn(8,4,association.FEATURE_WIDTH);g=torch.ones(8,4,dtype=torch.bool)
        for mode in ('association_static','arm_control','head_control'):
            net=association.AssociationResidual(mode)
            with torch.no_grad():net.layers[-1].weight.fill_(.1)
            changed=features.clone()
            if mode=='association_static':changed[:,:,6:18]+=3
            elif mode=='arm_control':changed[:,:,18:]+=3
            else:changed+=3
            torch.testing.assert_close(net(head,features,g),net(head,changed,g),atol=0,rtol=0)

    def test_old_arm_prefix_and_camera_exclusion(self):
        t,_,p,raw=example();view=np.ones(len(t),dtype=bool);view[2]=False
        old,old_gate,_=free.arm_features(t,p,view)
        f,g,_=association.association_features(t,p,raw,(1280,720),view)
        np.testing.assert_array_equal(g,old_gate);np.testing.assert_array_equal(f[:,:,:18],old)
        self.assertFalse(g[:3].any())

    def test_zero_modes_and_ineligible_fallback(self):
        t,_,p,raw=example();f,g,_=association.association_features(t,p,raw,(1280,720))
        base=np.linspace(.1,.9,len(t));head=np.zeros((len(t),association.HEAD_WIDTH),np.float32);c=np.ones(len(t),dtype=bool);c[0]=False
        for mode in association.MODES:
            net=association.AssociationResidual(mode)
            np.testing.assert_array_equal(association.refine_scores(base,head,f,g,c,[net]),base)
            with torch.no_grad():net.layers[-1].bias.fill_(1)
            np.testing.assert_array_equal(association.refine_scores(base,head,f,g,c,[net],strength=0),base)
            actual=association.refine_scores(base,head,f,g,c,[net]);active=c&g.any(axis=1)
            np.testing.assert_array_equal(actual[~active],base[~active]);self.assertTrue((actual[active]>base[active]).all())

    def test_bad_inputs_and_nonfinite_model(self):
        t,_,p,raw=example()
        with self.assertRaises(ValueError):association.association_features(t,p,raw,(0,720))
        raw[0,10]=np.inf
        with self.assertRaises(ValueError):association.association_features(t,p,raw,(1280,720))
        raw[0,10]=0;f,g,_=association.association_features(t,p,raw,(1280,720));net=association.AssociationResidual()
        with torch.no_grad():net.layers[-1].bias.fill_(float('nan'))
        with self.assertRaises(ValueError):association.refine_scores(np.ones(len(t))*.5,np.zeros((len(t),association.HEAD_WIDTH)),f,g,np.ones(len(t),dtype=bool),[net])


if __name__=='__main__':unittest.main()
