"""Parallel observations must preserve the base clock and explicit model recipe."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np
import torch

from badminton import hit_kinematics as kin, hit_trajectory_fusion as fusion
from badminton import hit_parallel_trajectory as parallel, hit_trajectory_package as package
from badminton import hit_rally_model as rally, hit_video


class ParallelTrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(); self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.rng = np.random.default_rng(731)

    def learned(self, mode='trajectory_arm'):
        net = fusion.TrajectoryFusion(mode)
        with torch.no_grad():
            for p in net.parameters():
                p.copy_(torch.from_numpy(self.rng.normal(0,.08,size=tuple(p.shape)).astype(np.float32)))
        return net.eval()

    def inputs(self):
        x = torch.from_numpy(self.rng.normal(size=(31,fusion.INPUT_WIDTH)).astype(np.float32))
        extra = self.rng.normal(size=(31,fusion.KINEMATIC_WIDTH)).astype(np.float32)
        pose = torch.from_numpy(self.rng.normal(size=(31,fusion.POSE_WIDTH)).astype(np.float32))
        gate = torch.arange(31) % 3 == 0
        return x, torch.from_numpy(parallel.combine_inputs(x.numpy(),extra)), pose, gate

    def test_zero_initialization_preserves_learned_outputs_and_has_gradient(self):
        x,xx,pose,gate = self.inputs()
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            for mode in fusion.MODES:
                old = self.learned(mode).to(device)
                net = parallel.ParallelTrajectoryFusion.from_fusion(old, 'raw')
                args = [v.to(device) for v in (x,xx,pose,gate)]
                for g in (args[3],torch.zeros_like(args[3])):
                    self.assertTrue(torch.equal(old(args[0],args[2],g),net(args[1],args[2],g)))
                net(args[1],args[2],args[3]).square().sum().backward()
                self.assertGreater(float(net.parallel_trajectory.weight.grad.abs().sum()),0)
                if mode != 'trajectory':self.assertGreater(float(net.parallel_arm.weight.grad.abs().sum()),0)
                for key,value in old.state_dict().items():self.assertTrue(torch.equal(value,net.state_dict()[key]))

    def test_raw_features_match_filter_bypass_and_preserve_camera_and_clock_boundaries(self):
        t = np.arange(80)/30; t[50:] += 3
        xy = np.column_stack((200+np.arange(80),300+np.arange(80)*.2));xy[18]=[1200,20]
        xy[33]=np.nan;view=np.ones(80,bool);view[39:43]=False
        norm=dict(center=np.zeros(104),scale=np.ones(104),pre_serve_window_s=.5)
        before=xy.copy()
        def bypass(times,points,size):
            p=np.asarray(points,float)
            return np.where(np.isfinite(p).all(axis=1)[:,None],p,np.nan),np.zeros(len(p),bool)
        with patch.object(kin,'clean_shuttle_track',bypass):
            expected,raw=fusion.trajectory_features(t,xy,(1280,720),norm,view)
        actual,features=fusion.trajectory_features(t,xy,(1280,720),norm,view,remove_spikes=False)
        np.testing.assert_array_equal(actual,expected);np.testing.assert_array_equal(features,raw)
        np.testing.assert_array_equal(xy,before);self.assertFalse(actual[~view].any())
        clean,_=fusion.trajectory_features(t,xy,(1280,720),norm,view)
        self.assertFalse(np.array_equal(clean,actual))
        for a,b in ((0,39),(43,50),(50,80)):
            isolated,_=fusion.trajectory_features(t[a:b],xy[a:b],(1280,720),norm,remove_spikes=False)
            np.testing.assert_array_equal(actual[a:b],isolated)

    def test_invalid_raw_tracks_and_parallel_arrays_rejected(self):
        for t,xy,size in [([0,0],np.ones((2,2)),(1280,720)),([0,1],np.ones((2,2)),(0,720)),([0,1],np.ones((1,2)),(1280,720))]:
            with self.assertRaises(ValueError):kin.kinematic_features(t,xy,size,remove_spikes=False)
        for flag in (0,1,'raw',None):
            with self.assertRaises(ValueError):kin.kinematic_features([0],[[1,2]],(1280,720),remove_spikes=flag)
        x,xx,pose,gate=self.inputs()
        for extra in (np.zeros((30,208)),np.zeros((31,207)),np.full((31,208),np.nan)):
            with self.assertRaises(ValueError):parallel.combine_inputs(x,extra)
        with self.assertRaises(ValueError):parallel.ParallelTrajectoryFusion(parallel_input='unknown')

    def export(self, source='raw', base='a'*64):
        net=parallel.ParallelTrajectoryFusion.from_fusion(self.learned(),source)
        with torch.no_grad():net.parallel_trajectory.weight.fill_(.002);net.parallel_arm.weight.fill_(.003)
        path=self.root/(source+'.npz')
        package.save_model(path,[net],strength=1.,score_cutoff=.7,base_sha256=base,training_plan_sha256='b'*64,training_epoch=3)
        return path,net

    def test_portable_weights_bind_input_recipe_and_roundtrip_nonzero_projections(self):
        x,xx,pose,gate=self.inputs()
        for source in parallel.INPUTS:
            path,net=self.export(source);model=package.load_model(path,expected_base_sha256='a'*64)
            self.assertEqual(model['parallel_input'],source);self.assertEqual(model['parallel_version'],parallel.VERSION)
            self.assertEqual(model['version'],2)
            self.assertTrue(torch.equal(net(xx,pose,gate),model['networks'][0](xx,pose,gate)))
            with self.assertRaises(ValueError):package.load_model(path,expected_base_sha256='c'*64)
        with self.assertRaises(ValueError):package.save_model(self.root/'mixed.npz',[self.export('raw')[1],self.export('clean')[1]],strength=1.,score_cutoff=.7,base_sha256='a'*64,training_plan_sha256='b'*64,training_epoch=1)

    def test_bad_feature_recipe_cannot_silently_load_as_legacy(self):
        path,_=self.export()
        with np.load(path,allow_pickle=False) as src:original=dict(src)
        mutations=[('version',1),('parallel_input','other'),('parallel_version','other'),('parallel_input',None),('m0_parallel_arm.weight',None),('m0_parallel_trajectory.weight',np.zeros((96,207),np.float32)),('m0_parallel_trajectory.weight',np.full((96,208),np.nan,np.float32))]
        for key,value in mutations:
            damaged=dict(original)
            if value is None:del damaged[key]
            else:damaged[key]=value
            np.savez(self.root/'bad.npz',**damaged)
            with self.subTest(key=key,value=str(value)[:20]):
                with self.assertRaises(ValueError):package.load_model(self.root/'bad.npz',expected_base_sha256='a'*64)

    def test_video_features_preserve_base_pose_candidates_and_select_parallel_input(self):
        t=np.arange(80)/30;xy=np.column_stack((200+np.arange(80),300+np.arange(80)*.2));xy[18]=[1200,20]
        view=np.ones(80,bool);view[38:42]=False
        norm=dict(center=np.zeros(104),scale=np.ones(104),pre_serve_window_s=.5)
        def score(clock,*args):
            return {k:np.full(len(clock),True if k in ('eligible','clean_seen') else .4,dtype=bool if k in ('eligible','clean_seen') else float) for k in package.PRED_KEYS}
        pose_parts=(np.zeros((80,12),np.float32),np.zeros((80,12),np.float32),np.zeros(80,bool),None)
        with patch.object(rally,'score_track',side_effect=score),patch.object(package.arm,'forward_motion',return_value=pose_parts):
            original=package.video_features(t,xy,(1280,720),view,{},norm)
            for source in parallel.INPUTS:
                actual=package.video_features(t,xy,(1280,720),view,{},norm,parallel_input=source)
                for k,v in original[0].items():np.testing.assert_array_equal(actual[0][k],v)
                for i in (2,3,4):np.testing.assert_array_equal(actual[i],original[i])
                np.testing.assert_array_equal(actual[1][:,:244],original[1])
                track=fusion.trajectory_features(t,xy,(1280,720),norm,view,remove_spikes=source=='clean')[0]
                np.testing.assert_array_equal(actual[1][:,244:],track)

    def test_legacy_tree_combination_fails_before_tracker_and_output_creation(self):
        basepath=self.root/'base.npz';np.savez(basepath,version=rally.NORM_VERSIONS['frame'],norm_scope='frame')
        path,_=self.export(base=sha256(basepath.read_bytes()).hexdigest())
        output=self.root/'out.json'
        with patch.object(rally,'load_model',return_value={}),patch.object(hit_video,'detect_shuttle') as tracker:
            with self.assertRaisesRegex(ValueError,'parallel'):
                hit_video.predict_video(self.root/'source.mp4',output,cache_dir=self.root/'cache',device='cpu',mode='pose',model_path=basepath,fusion_model_path=path,tree_model_path=self.root/'tree.npz')
            tracker.assert_not_called();self.assertFalse(output.exists())


if __name__=='__main__':unittest.main()
