"""Check portable selected residuals, base-model binding and invalid archives."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import torch
from badminton import hit_arm_motion as arm, hit_video
from scripts.validate_hit_arm_motion import moving


class ArmArchiveTests(unittest.TestCase):
    def setUp(self):
        folder=TemporaryDirectory();self.addCleanup(folder.cleanup)
        self.root=Path(folder.name);self.path=self.root/'arm.npz'
        self.base='a'*64;self.plan='b'*64

    def export(self, mode='motion_geometry'):
        nets=[arm.MotionResidual(mode).eval(),arm.MotionResidual(mode).eval()]
        with torch.no_grad():
            nets[0].layers[-1].bias.fill_(.4)
            nets[1].layers[-1].bias.fill_(-.1)
        arm.save_model(self.path,nets,strength=.5,base_sha256=self.base,
                       training_plan_sha256=self.plan,training_epoch=51)
        return nets

    def test_all_modes_round_trip_exactly_with_selected_strength(self):
        times,ball,pose,preds=moving()
        geo,motion,gate,anchors=arm.forward_motion(times,ball,pose)
        for mode in arm.MODES:
            nets=self.export(mode)
            model=arm.load_model(self.path,expected_base_sha256=self.base)
            self.assertEqual((model['mode'],model['strength'],model['training_epoch']),(mode,.5,51))
            self.assertEqual(model['training_plan_sha256'],self.plan)
            expected=arm.residual_boost(preds,geo,motion,gate,anchors,nets,strength=.5)
            actual=arm.residual_boost(preds,geo,motion,gate,anchors,model['networks'],strength=model['strength'])
            np.testing.assert_array_equal(actual,expected)
            self.assertTrue(all(not n.training for n in model['networks']))

    def test_different_base_model_rejected(self):
        self.export()
        with self.assertRaisesRegex(ValueError,'different base'):
            arm.load_model(self.path,expected_base_sha256='c'*64)

    def test_bad_versions_and_selection_metadata_rejected(self):
        self.export()
        with np.load(self.path,allow_pickle=False) as z:original={k:z[k] for k in z.files}
        mutations={'version':np.array(9),'kind':np.array('wrong'),'motion_version':np.array('other'),
                   'ensemble_size':np.array(0),'strength':np.array(np.nan),'mode':np.array('bad'),
                   'training_plan_sha256':np.array('bad'),'training_epoch':np.array(-1)}
        for key,value in mutations.items():
            with self.subTest(field=key):
                np.savez(self.root/'bad.npz',**dict(original,**{key:value}))
                with self.assertRaises(ValueError):arm.load_model(self.root/'bad.npz',expected_base_sha256=self.base)

    def test_missing_or_nonfinite_or_wrong_shape_weights_rejected(self):
        self.export()
        with np.load(self.path,allow_pickle=False) as z:original={k:z[k] for k in z.files}
        key='m0_layers.0.weight'
        for value in (None,np.full_like(original[key],np.nan),original[key][:-1],original[key].astype(np.float64)):
            damaged=dict(original)
            if value is None:del damaged[key]
            else:damaged[key]=value
            np.savez(self.root/'bad.npz',**damaged)
            with self.assertRaises(ValueError):arm.load_model(self.root/'bad.npz',expected_base_sha256=self.base)

    def test_invalid_selection_cannot_be_exported(self):
        net=arm.MotionResidual()
        with self.assertRaises(ValueError):arm.save_model(self.path,[net],strength=2.,base_sha256=self.base,
                                                        training_plan_sha256=self.plan,training_epoch=51)
        with torch.no_grad():net.layers[-1].bias.fill_(np.nan)
        with self.assertRaises(ValueError):arm.save_model(self.path,[net],strength=.5,base_sha256=self.base,
                                                        training_plan_sha256=self.plan,training_epoch=51)

    def test_video_mode_and_output_guards_before_inference(self):
        with self.assertRaisesRegex(ValueError,"mode='pose'"):
            hit_video.predict_video(self.root/'source.mp4',self.root/'out.json',
                                    cache_dir=self.root/'cache',arm_model_path=self.path)
        protected=self.root/'arm.json'
        with self.assertRaisesRegex(ValueError,'distinct'):
            hit_video.predict_video(self.root/'source.mp4',protected,cache_dir=self.root/'cache',
                                    arm_model_path=protected,mode='pose')


if __name__=='__main__':unittest.main()
