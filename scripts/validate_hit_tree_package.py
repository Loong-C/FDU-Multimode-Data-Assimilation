"""Model bindings, unclipped tree scoring and native-clock video integration."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import torch
from badminton import hit_tree_package as package, hit_tree_residual as tree
from badminton import hit_trajectory_package as video_package, hit_trajectory_fusion as fusion, hit_video
from scripts.hit_event_tree_training import constant_tree
from scripts.validate_hit_temporal_calibration import predictions, POLICY


class TreePackageTests(unittest.TestCase):
    def setUp(self):
        temporary=TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name);self.path=self.root/'trees.npz'
        self.base='a'*64;self.fusion='b'*64
        self.options=dict(score_cutoff=.7,base_sha256=self.base,fusion_sha256=self.fusion,
                          training_plan_sha256='c'*64,training_iteration=80,checkpoint_sha256='d'*64)

    def load(self,path=None,**kwargs):
        return package.load_model(path or self.path,**dict(expected_base_sha256=self.base,
            expected_fusion_sha256=self.fusion,**kwargs))

    def inputs(self):
        torch.manual_seed(91);n=17;rng=np.random.default_rng(19)
        x=rng.normal(size=(n,244)).astype(np.float32);pose=rng.normal(size=(n,24)).astype(np.float32)
        gate=np.arange(n)%2==0;candidates=np.arange(n)%3!=0
        nets=[fusion.TrajectoryFusion().eval(),fusion.TrajectoryFusion().eval()]
        with torch.no_grad():
            for i,net in enumerate(nets):net.trajectory[-1].weight.fill_(.02);net.trajectory[-1].bias.fill_(i*.2)
        return predictions(n),x,pose,gate,candidates,dict(networks=nets,strength=1.)

    def test_round_trip_preserves_arrays_and_selection(self):
        for forest in (tree.empty_forest(),tree.append_tree(constant_tree(.25),constant_tree(-.1))):
            package.save_model(self.path,forest,**self.options);loaded=self.load()
            for k,v in forest.items():np.testing.assert_array_equal(loaded['forest'][k],v)
            for k,v in self.options.items():self.assertEqual(loaded[k],v)

    def test_wrong_binding_and_bad_selection_rejected(self):
        package.save_model(self.path,constant_tree(.1),**self.options)
        for binding in ('expected_base_sha256','expected_fusion_sha256'):
            options=dict(expected_base_sha256=self.base,expected_fusion_sha256=self.fusion)
            for invalid in ('e'*64,'bad'):
                options[binding]=invalid
                with self.assertRaises(ValueError):package.load_model(self.path,**options)
        for changes in (dict(score_cutoff=0.),dict(score_cutoff=np.inf),dict(training_iteration=True),
                        dict(training_iteration=-1),dict(checkpoint_sha256='bad')):
            with self.assertRaises(ValueError):package.save_model(self.path,constant_tree(.1),**(self.options|changes))

    def test_malformed_metadata_arrays_and_graphs_rejected(self):
        package.save_model(self.path,constant_tree(.1),**self.options)
        with np.load(self.path,allow_pickle=False) as src:original=dict(src)
        mutations=dict(kind='bad',version=9,feature_count=1,tree_version='bad',fusion_version='bad',
                       training_iteration=True,score_cutoff=[.7],depth=-1,value=[np.nan],
                       roots=np.array([0.]),left=np.array([1],np.int64),feature=np.array([269],np.int64))
        for key,value in mutations.items():
            path=self.root/'bad.npz';np.savez(path,**(original|{key:value}))
            with self.subTest(key=key),self.assertRaises(ValueError):self.load(path)
        for key in ('roots','value','fusion_sha256'):
            damaged=original.copy();del damaged[key];np.savez(self.root/'bad.npz',**damaged)
            with self.assertRaises(ValueError):self.load(self.root/'bad.npz')

    def test_empty_forest_scores_are_exact_original_fusion(self):
        pred,x,pose,gate,candidates,fused=self.inputs()
        old,old_pred=fusion.calibrated_scores(pred,x,pose,gate,candidates,fused['networks'],POLICY,strength=1.)
        scores,out=package.calibrated_scores(pred,x,pose,gate,candidates,fused,dict(forest=tree.empty_forest()),POLICY)
        np.testing.assert_array_equal(scores,old)
        for key in out:np.testing.assert_array_equal(out[key],old_pred[key])
        self.assertIsNot(out['eligible'],candidates)

    def test_correction_is_added_before_logit_clipping(self):
        pred,x,pose,gate,candidates,fused=self.inputs()
        with torch.no_grad():
            for net in fused['networks']:
                net.trajectory[-1].weight.zero_();net.trajectory[-1].bias.fill_(100.)
        score,_=package.calibrated_scores(pred,x,pose,gate,candidates,fused,dict(forest=constant_tree(-100.)),POLICY)
        logits,_=package.context.base_logits(pred,POLICY)
        expected=np.where(candidates,1/(1+np.exp(-np.clip((logits+100.)-100.,-30,30))),0.)
        np.testing.assert_array_equal(score,expected)
        self.assertTrue((score[candidates]<.999).all())

    def test_empty_candidates_do_not_invoke_network(self):
        pred,x,pose,gate,candidates,fused=self.inputs();candidates[:]=False
        with patch.object(fused['networks'][0],'forward') as forward:
            scores,out=package.calibrated_scores(pred,x,pose,gate,candidates,fused,dict(forest=constant_tree(2.)),POLICY)
        forward.assert_not_called();self.assertFalse(scores.any());self.assertFalse(out['eligible'].any())

    def test_invalid_strength_candidates_and_nonfinite_network_rejected(self):
        pred,x,pose,gate,candidates,fused=self.inputs();model=dict(forest=tree.empty_forest())
        with self.assertRaises(ValueError):package.calibrated_scores(pred,x,pose,gate,candidates,fused|dict(strength=.5),model,POLICY)
        with self.assertRaises(ValueError):package.calibrated_scores(pred,x,pose,gate,candidates.astype(int),fused,model,POLICY)
        with torch.no_grad():fused['networks'][0].trajectory[-1].bias.fill_(float('nan'))
        with self.assertRaises(ValueError):package.calibrated_scores(pred,x,pose,gate,candidates,fused,model,POLICY)

    def test_video_guards_reject_before_tracker(self):
        common=dict(cache_dir=self.root/'cache',tree_model_path=self.path)
        with patch.object(hit_video,'detect_shuttle') as tracker:
            for options in (dict(mode='pose'),dict(mode='pose',arm_model_path=self.root/'arm.npz'),
                            dict(mode='track',fusion_model_path=self.root/'fusion.npz')):
                with self.assertRaises(ValueError):hit_video.predict_video(self.root/'in.mp4',self.root/'out.json',**common,**options)
            with self.assertRaisesRegex(ValueError,'distinct'):
                hit_video.predict_video(self.root/'in.mp4',self.root/'tree.json',mode='pose',cache_dir=self.root/'cache',
                    fusion_model_path=self.root/'fusion.npz',tree_model_path=self.root/'tree.json')
            tracker.assert_not_called()

    def test_tree_cutoff_and_camera_source_clock_are_used(self):
        times=np.arange(12)/25;view=np.array([True]*5+[False]*2+[True]*5)
        xy=np.ones((12,2));pose=dict(times=times,xy=xy,quality=xy,height=xy)
        pred={k:np.ones(12,dtype=bool if k in ('eligible','clean_seen') else float) for k in video_package.PRED_KEYS}
        scores=np.zeros(12);scores[[2,9]]=.7
        base=dict(score_cutoff=.8,separation_s=.22,offset_gain=0.)
        with patch.object(video_package,'video_features',return_value=(pred,None,None,None,None)), \
             patch.object(package,'calibrated_scores',return_value=(scores,pred)) as calibrated, \
             patch.object(video_package.hit_wrist,'rescue_events',side_effect=lambda t,r,v,p,e,**kw:e):
            events=video_package.video_contacts(times,xy,xy,(640,360),view,pose,base,dict(score_cutoff=.9),tree_model=dict(score_cutoff=.65))
        self.assertEqual([e['frame'] for e in events],[1,8]);self.assertEqual([e['peak_frame'] for e in events],[2,9])
        self.assertTrue(all(e['time_s']==times[e['frame']] for e in events));calibrated.assert_called_once()


if __name__=='__main__':unittest.main()
