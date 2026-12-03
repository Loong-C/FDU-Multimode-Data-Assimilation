"""Check retained event support and relative timing gradients independently."""
import copy,unittest
import numpy as np
import torch
from scripts.hit_positive_timing import filter_positive_timing,positive_timing_objective
from scripts.hit_event_tree_training import pack_groups


class PositiveTimingTests(unittest.TestCase):
    def test_filter_uses_output_time_and_retains_metadata(self):
        t=np.arange(8)*.04;p=np.arange(8);p[2]=0
        groups=[dict(reference_frame=3,frames=[2,3,4],extra={'a':1})];old=copy.deepcopy(groups)
        r=filter_positive_timing(t,p,groups,[[.12,.12]])
        self.assertEqual(r['positive_groups'],[dict(reference_frame=3,frames=[3,4],extra={'a':1})])
        self.assertEqual(r['timing_pairs'][0]['misaligned_frames'],[2]);self.assertEqual(groups,old)

    def test_closed_interval_and_tolerance_endpoints(self):
        t=np.arange(10)*.025;r=filter_positive_timing(t,np.arange(10),[dict(frames=[1,2,3,4,5,6,7,8])],[[.10,.15]])
        self.assertEqual(r['positive_groups'][0]['frames'],[2,3,4,5,6,7,8])

    def test_no_supported_event_is_silently_dropped(self):
        with self.assertRaises(ValueError):filter_positive_timing(np.arange(9)*.04,np.arange(9),[dict(frames=[1,2])],[[.3,.3]])

    def test_missing_projection_not_retained_as_positive(self):
        t=np.arange(8)*.04;p=np.arange(8);p[3]=-1
        r=filter_positive_timing(t,p,[dict(frames=[2,3,4])],[[.12,.12]])
        self.assertEqual(r['positive_groups'][0]['frames'],[2,4]);self.assertEqual(r['removed_members'],1)

    def test_shifted_clock_and_invalid_overlap(self):
        t=np.arange(8)*.04;groups=[dict(frames=[1,2,3])]
        a=filter_positive_timing(t,np.arange(8),groups,[[.08,.08]])
        b=filter_positive_timing(t+2000,np.arange(8),groups,[[2000.08,2000.08]])
        self.assertEqual(a['positive_groups'],b['positive_groups'])
        with self.assertRaises(ValueError):filter_positive_timing(t,np.arange(8),groups*2,[[.08,.08],[.08,.08]])

    def test_rank_gradient_and_diagonal_against_torch(self):
        x=np.array([.3,-.1,.7,-.2,.4,.1]);base=np.arange(6)*.05
        a=pack_groups([dict(rows=[0,1],weight=4),dict(rows=[3],weight=1)],6)
        b=pack_groups([dict(rows=[2],weight=4),dict(rows=[4,5],weight=1)],6)
        loss,g,h=positive_timing_objective(x,base,a,b,coefficient=.05)
        z=torch.tensor(x,dtype=torch.float64,requires_grad=True);v=z+torch.tensor(base)
        expected=.05*(4*torch.nn.functional.softplus(v[2]-v[:2].max())+torch.nn.functional.softplus(v[4:].max()-v[3]))/5
        gradient,=torch.autograd.grad(expected,z,create_graph=True)
        diagonal=np.array([torch.autograd.grad(gradient[i],z,retain_graph=True)[0][i].item() for i in range(6)])
        self.assertAlmostEqual(loss,expected.item());np.testing.assert_allclose(g,gradient.detach().numpy(),atol=1e-14);np.testing.assert_allclose(h,diagonal,atol=1e-14)

    def test_tied_maxima_share_rank_gradient(self):
        a=pack_groups([dict(rows=[0,1],weight=1)],4);b=pack_groups([dict(rows=[2,3],weight=1)],4)
        _,g,_=positive_timing_objective(np.zeros(4),np.zeros(4),a,b,coefficient=1.)
        np.testing.assert_array_equal(g,[-.25,-.25,.25,.25])
        loss,g,h=positive_timing_objective(np.zeros(4),np.zeros(4),a,b,coefficient=0.)
        self.assertEqual(loss,0);self.assertFalse(g.any());self.assertFalse(h.any())

    def test_rank_rejects_overlapping_pair(self):
        a=pack_groups([dict(rows=[0,1],weight=1)],3);b=pack_groups([dict(rows=[1,2],weight=1)],3)
        with self.assertRaises(ValueError):positive_timing_objective(np.zeros(3),np.zeros(3),a,b)


if __name__=='__main__':unittest.main()
