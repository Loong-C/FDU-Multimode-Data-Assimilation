"""Controlled cache replacement: real clock/context semantics and no label drift."""
import unittest
import numpy as np

from badminton import hit_temporal_calibration as context
from scripts.hit_fusion_rebase import PRED_KEYS, REPLACED_KEYS, replace_base_outputs


class FusionRebaseTests(unittest.TestCase):
    def source(self):
        clock=np.arange(16,dtype=float)*.04
        p={key:np.linspace(.1,.8,16) for key in context.HEADS}
        p.update(offset_s=np.zeros(16),eligible=np.ones(16,bool),clean_seen=np.ones(16,bool))
        view=np.ones(16,bool);view[7:9]=False
        x,c,a=context.head_context(clock,p,view)
        return dict(times=clock,main_view=view,context=x,candidates=c,context_anchors=a,
            targets=np.linspace(0,1,16).astype(np.float32),loss_mask=np.arange(16)%3!=0,
            trajectory=np.arange(16*208).reshape(16,208).astype(np.float32),**p)

    def test_identity_reproduces_every_array(self):
        source=self.source();out=replace_base_outputs(source,source)
        self.assertEqual(set(out),set(source))
        for key in source:
            np.testing.assert_array_equal(out[key],source[key]);self.assertEqual(out[key].dtype,source[key].dtype)
            self.assertFalse(np.shares_memory(out[key],source[key]))

    def test_changes_only_outputs_and_context_without_mutation(self):
        source=self.source();p={k:source[k].copy() for k in PRED_KEYS};p['p_hit'][:]=.9;p['offset_s'][:]=.015
        out=replace_base_outputs(source,p)
        for key in set(source)-set(REPLACED_KEYS):np.testing.assert_array_equal(out[key],source[key])
        expected,_,_=context.head_context(source['times'],p,source['main_view'])
        np.testing.assert_array_equal(out['context'],expected)
        self.assertFalse(np.array_equal(out['context'],source['context']))
        self.assertTrue((source['offset_s']==0).all())
        out['targets'][:]=0;self.assertGreater(source['targets'].sum(),0)

    def test_camera_domains_do_not_share_changed_heads(self):
        source=self.source();p={k:source[k].copy() for k in PRED_KEYS};p['p_hit'][9:]=.98
        out=replace_base_outputs(source,p)
        np.testing.assert_array_equal(out['context'][:7],source['context'][:7])
        self.assertFalse(np.array_equal(out['context'][9:],source['context'][9:]))

    def test_rejects_eligibility_or_clean_observation_change(self):
        for key in ('eligible','clean_seen'):
            source=self.source();p={k:source[k].copy() for k in PRED_KEYS};p[key][2]=False
            with self.assertRaises(ValueError):replace_base_outputs(source,p)

    def test_rejects_changed_candidate_or_sampling_support(self):
        for key in ('candidates','context_anchors'):
            source=self.source();p={k:source[k].copy() for k in PRED_KEYS}
            if key=='candidates':source[key][0]=not source[key][0]
            else:source[key][0,0]+=1
            with self.assertRaises(ValueError):replace_base_outputs(source,p)

    def test_rejects_invalid_prediction_values(self):
        for key,value in (('p_hit',1.1),('p_live',-.1),('offset_s',.081),('p_serve',float('nan'))):
            source=self.source();p={k:source[k].copy() for k in PRED_KEYS};p[key][0]=value
            with self.assertRaises(ValueError):replace_base_outputs(source,p)

    def test_rejects_missing_or_misaligned_predictions(self):
        source=self.source()
        for missing in (True,False):
            p={k:source[k].copy() for k in PRED_KEYS}
            if missing:del p['offset_s']
            else:p['p_hit']=p['p_hit'][:-1]
            with self.assertRaises(ValueError):replace_base_outputs(source,p)


if __name__=='__main__':unittest.main()
