"""Tree routing, source gating, export integrity and full-objective derivatives."""
import copy,unittest
import numpy as np
import torch
from sklearn.tree import DecisionTreeRegressor
from badminton.hit_tree_residual import FEATURE_COUNT,encode_inputs,empty_forest,validate_forest,predict_correction,append_tree
from scripts.hit_event_tree_training import pack_groups,event_objective,export_tree,constant_tree
from scripts.hit_event_training import weighted_peak_bce


class TreeResidualTests(unittest.TestCase):
    def test_gated_pose_values_cannot_leak(self):
        x=np.ones((3,244),np.float32);p=np.ones((3,24),np.float32);g=np.array([True,False,True])
        a=encode_inputs(x,p,g);p[1]=1000;b=encode_inputs(x,p,g)
        np.testing.assert_array_equal(a,b);self.assertEqual(a.shape,(3,269));self.assertFalse(a[1,244:].any())

    def test_invalid_encoding_is_rejected(self):
        with self.assertRaises(ValueError):encode_inputs(np.zeros((2,244)),np.zeros((2,24)),np.ones(2))
        with self.assertRaises(ValueError):encode_inputs(np.zeros((2,243)),np.zeros((2,24)),np.ones(2,bool))

    def test_empty_forest_is_exact_zero(self):
        x=np.zeros((9,FEATURE_COUNT),np.float32)
        np.testing.assert_array_equal(predict_correction(x,empty_forest()),np.zeros(9))
        self.assertEqual(predict_correction(x[:0],empty_forest()).shape,(0,))

    def test_constant_append_preserves_inputs_and_addition_order(self):
        forest=empty_forest();tree=constant_tree(.25);first=append_tree(forest,tree);second=append_tree(first,constant_tree(-.1))
        self.assertEqual(len(forest['value']),0);np.testing.assert_array_equal(tree['value'],[.25])
        np.testing.assert_array_equal(predict_correction(np.zeros((4,FEATURE_COUNT)),second),np.full(4,.25-.1))

    def test_export_matches_real_regressor_with_leaf_clipping(self):
        rng=np.random.default_rng(918);x=rng.normal(size=(180,FEATURE_COUNT)).astype(np.float32)
        y=np.where(x[:,0]>.2,4.,-3.)+x[:,1]
        reg=DecisionTreeRegressor(max_depth=4,min_samples_leaf=4,random_state=771).fit(x,y,sample_weight=np.linspace(.2,2.,len(x)))
        tree=export_tree(reg,scale=.1,leaf_limit=2.5)
        np.testing.assert_array_equal(predict_correction(x,tree),np.clip(reg.predict(x),-2.5,2.5)*.1)

    def test_routing_uses_float32_like_training_backend(self):
        x=np.zeros((4,FEATURE_COUNT),np.float32);x[:,0]=[0,0,1,1]
        reg=DecisionTreeRegressor(max_depth=1,random_state=1).fit(x,[0.,0.,1.,1.]);tree=export_tree(reg)
        probe=np.zeros((1,FEATURE_COUNT),np.float64);probe[0,0]=.5+1e-10
        np.testing.assert_array_equal(predict_correction(probe,tree),reg.predict(probe))

    def test_malformed_graphs_are_rejected(self):
        tree=dict(roots=np.array([0]),left=np.array([1,1,2]),right=np.array([2,1,2]),
                  feature=np.array([0,0,0]),threshold=np.array([0.,0.,0.]),value=np.array([0.,1.,-1.]),depth=1)
        validate_forest(tree)
        for key,value in (('left',np.array([0,1,2])),('right',np.array([1,1,2])),('depth',0),
                          ('value',np.array([1.,1.,-1.])),('feature',np.array([FEATURE_COUNT,0,0]))):
            bad=copy.deepcopy(tree);bad[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):validate_forest(bad)

    def test_nonfinite_input_and_values_are_rejected(self):
        x=np.zeros((1,FEATURE_COUNT));x[0,0]=np.nan
        with self.assertRaises(ValueError):predict_correction(x,empty_forest())
        bad=constant_tree(0.);bad['value'][0]=np.inf
        with self.assertRaises(ValueError):validate_forest(bad)


class EventTreeObjectiveTests(unittest.TestCase):
    def data(self):
        pos=pack_groups([dict(rows=[0,1],weight=2.),dict(rows=[2],weight=1.)],6)
        neg=pack_groups([dict(rows=[3,4],weight=1.)],6)
        return pos,neg,np.array([.01,.01,0.,.01,.01,.05])

    def test_gradient_and_curvature_by_finite_differences(self):
        pos,neg,penalty=self.data();base=np.array([-.5,.1,1.,.7,-.2,.3]);d=np.array([.2,-.1,.1,.3,.1,-.2])
        loss,g,h,_=event_objective(d,base,pos,neg,penalty);eps=1e-5
        for i in range(len(d)):
            shift=np.eye(len(d))[i]*eps
            lo,gl,_,_=event_objective(d-shift,base,pos,neg,penalty);hi,gh,_,_=event_objective(d+shift,base,pos,neg,penalty)
            self.assertAlmostEqual(g[i],(hi-lo)/(2*eps),places=8)
            self.assertAlmostEqual(h[i],(gh[i]-gl[i])/(2*eps),places=8)

    def test_mean_loss_and_tied_gradient_match_torch(self):
        pos,neg,penalty=self.data();base=np.array([0.,0.,1.,2.,-1.,.2]);d=np.zeros(6)
        loss,g,_,_=event_objective(d,base,pos,neg,penalty)
        values=torch.tensor(base,requires_grad=True);reference=0.
        for group,label in ((pos,1.),(neg,0.)):
            reference=reference+.5*weighted_peak_bce(values[torch.from_numpy(group['indices'])],torch.from_numpy(group['valid']),
                torch.full((len(group['weights']),),label,dtype=torch.float64),torch.from_numpy(group['weights']))
        expected=torch.autograd.grad(reference,values)[0].numpy()
        np.testing.assert_allclose(g,expected,rtol=1e-12,atol=1e-12);self.assertAlmostEqual(loss,float(reference.detach()),places=12)
        self.assertEqual(g[0],g[1])

    def test_unknown_background_has_only_the_correction_prior(self):
        pos,neg,penalty=self.data();d=np.zeros(6);d[5]=.4
        _,g,h,_=event_objective(d,np.zeros(6),pos,neg,penalty)
        self.assertAlmostEqual(g[5],.04);self.assertAlmostEqual(h[5],.1)

    def test_padded_rows_receive_no_event_gradient(self):
        pos=pack_groups([dict(rows=[0,1],weight=1.),dict(rows=[2],weight=1.)],5)
        neg=pack_groups([dict(rows=[3,4],weight=1.)],5)
        _,g,_,_=event_objective(np.zeros(5),np.array([-2.,1.,.5,1.,0.]),pos,neg,np.zeros(5))
        self.assertEqual(g[0],0.);self.assertEqual(g[4],0.)

    def test_empty_and_invalid_groups_are_rejected(self):
        for rows in ([],[1,1],[9],[-1],[.5]):
            with self.subTest(rows=rows),self.assertRaises(ValueError):pack_groups([dict(rows=rows,weight=1.)],5)
        with self.assertRaises(ValueError):pack_groups([],5)

    def test_extreme_logits_remain_finite(self):
        pos,neg,penalty=self.data()
        loss,g,h,_=event_objective(np.zeros(6),np.array([-1000.,-1001.,1000.,1000.,999.,0.]),pos,neg,penalty)
        self.assertTrue(np.isfinite(loss));self.assertTrue(np.isfinite(g).all());self.assertTrue(np.isfinite(h).all())

    def test_negative_prior_and_invalid_shapes_are_rejected(self):
        pos,neg,penalty=self.data();penalty[0]=-1
        with self.assertRaises(ValueError):event_objective(np.zeros(6),np.zeros(6),pos,neg,penalty)
        with self.assertRaises(ValueError):event_objective(np.zeros(5),np.zeros(6),pos,neg,np.zeros(6))


if __name__=='__main__':unittest.main()
