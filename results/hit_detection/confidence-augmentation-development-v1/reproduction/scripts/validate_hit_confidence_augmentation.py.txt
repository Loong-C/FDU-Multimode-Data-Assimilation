import unittest
import numpy as np
from badminton import hit_temporal_calibration as context
from scripts.hit_confidence_augmentation import attenuate_probability, weakened_fusion_inputs


class HitConfidenceAugmentationTests(unittest.TestCase):
    def fixture(self):
        t=np.arange(20)*.04
        p={k:np.linspace(.1,.9,20) for k in context.HEADS}
        p['eligible']=np.ones(20,bool);p['eligible'][:2]=False;p['p_hit'][:2]=0
        view=np.ones(20,bool);view[8:10]=False
        head,candidate,anchors=context.head_context(t,p,view)
        source=dict(times=t,main_view=view,context=head,candidates=candidate,context_anchors=anchors,
            fusion_x=np.column_stack((head,np.arange(20*208).reshape(20,208))).astype(np.float32),
            labels=np.arange(20),offset_s=np.linspace(-.03,.03,20),**p)
        return source,dict(bounce_weight=.45,live_weight=.25,serve_boost=.25)

    def test_odds_shift_endpoints_and_identity(self):
        p=np.array([0,.01,.2,.5,.8,.99,1.])
        a=attenuate_probability(p,2.)
        np.testing.assert_allclose(np.log(a[1:-1]/(1-a[1:-1])),np.log(p[1:-1]/(1-p[1:-1]))-2,atol=1e-12)
        np.testing.assert_array_equal(a[[0,-1]],[0,1]);self.assertTrue((a<=p).all())
        np.testing.assert_array_equal(attenuate_probability(p,0),p)

    def test_source_and_non_hit_features_unchanged(self):
        source,policy=self.fixture();before={k:v.copy() for k,v in source.items()}
        out=weakened_fusion_inputs(source,policy)
        columns=np.arange(source['fusion_x'].shape[1]);keep=(columns>=36)|(columns%4!=0)
        np.testing.assert_array_equal(out['features'][:,keep],source['fusion_x'][:,keep])
        self.assertFalse(np.array_equal(out['features'],source['fusion_x']))
        for key in before:np.testing.assert_array_equal(source[key],before[key])

    def test_zero_shift_reproduces_prior_and_features(self):
        source,policy=self.fixture();out=weakened_fusion_inputs(source,policy,logit_shift=0)
        np.testing.assert_array_equal(out['features'],source['fusion_x'])
        np.testing.assert_array_equal(out['base_logits'],context.base_logits(source,policy)[0])

    def test_composite_prior_includes_changed_serve_interaction(self):
        source,policy=self.fixture();out=weakened_fusion_inputs(source,policy)
        pred=dict(source,p_hit=out['p_hit'])
        np.testing.assert_array_equal(out['base_logits'],context.base_logits(pred,policy)[0])
        np.testing.assert_array_equal(out['p_hit'][~source['eligible']],source['p_hit'][~source['eligible']])
        np.testing.assert_array_equal(out['base_logits'][~source['eligible']],-8*np.ones(2))
        self.assertGreater(np.max(abs((context.base_logits(source,policy)[0]-2)[2:]-out['base_logits'][2:])),1e-3)

    def test_camera_exclusions_and_clock_gap_preserved(self):
        source,policy=self.fixture();source['times'][12:]+=1.
        h,c,a=context.head_context(source['times'],source,source['main_view'])
        source.update(context=h,candidates=c,context_anchors=a);source['fusion_x'][:,:36]=h
        out=weakened_fusion_inputs(source,policy)
        np.testing.assert_array_equal(out['features'][8:10,:36],np.zeros((2,36)))
        pred=dict(source,p_hit=out['p_hit']);expected,_,_=context.head_context(source['times'],pred,source['main_view'])
        np.testing.assert_array_equal(out['features'][:,:36],expected)

    def test_invalid_inputs_and_changed_support_rejected(self):
        for p,shift in (([1.1],2),([float('nan')],2),([.5],-1),([.5],21),([.5],float('inf'))):
            with self.assertRaises(ValueError):attenuate_probability(p,shift)
        for field in ('candidates','context_anchors','fusion_x'):
            source,policy=self.fixture()
            if field=='candidates':source[field][0]=not source[field][0]
            elif field=='context_anchors':source[field][0,0]+=1
            else:source[field][0,0]+=1
            with self.assertRaises(ValueError):weakened_fusion_inputs(source,policy)


if __name__=='__main__':unittest.main()
