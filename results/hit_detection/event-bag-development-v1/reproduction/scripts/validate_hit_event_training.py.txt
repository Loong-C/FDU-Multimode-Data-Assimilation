"""Clock, supervision isolation and gradient checks for candidate-bag training."""
import unittest
import numpy as np
import torch
from scripts.hit_event_training import event_bags, weighted_peak_bce


class EventBagTests(unittest.TestCase):
    def example(self, fps=30):
        t=np.arange(90)/fps; refs=np.array([15,45,75]); mask=np.ones(90,dtype=bool)
        y=np.exp(-.5*(np.min(abs(t[:,None]-t[refs]),axis=1)/.08)**2)
        return t, refs, mask.copy(), mask, y

    def test_native_time_and_shift(self):
        for fps in (25,30,60):
            t,r,c,m,y=self.example(fps)
            a=event_bags(t,r,c,m,y)
            self.assertEqual(a,event_bags(t+1500,r,c,m,y))
            self.assertEqual(len(a['positive']),3)
            for b in a['positive']:
                self.assertIn(b['reference_frame'],b['frames'])
                self.assertTrue((abs(t[b['frames']]-t[b['reference_frame']])<=.05+1e-9).all())

    def test_exclusion_masks_and_unrepresented_reference(self):
        t,r,c,m,y=self.example(); c[15]=False; m[45]=False
        a=event_bags(t,r,c,m,y)
        self.assertEqual(a['unrepresented_references'],[15,45])
        self.assertEqual([b['reference_frame'] for b in a['positive']],[75])
        for frames in [b['frames'] for b in a['positive']]+a['negative']:
            self.assertTrue((c[frames]&m[frames]).all())

    def test_nearest_ownership_and_tie(self):
        t=np.arange(11)/100; r=np.array([3,7]); m=np.ones(11,dtype=bool)
        a=event_bags(t,r,m,m,np.ones(11))
        self.assertIn(5,a['positive'][0]['frames'])
        self.assertNotIn(5,a['positive'][1]['frames'])
        frames=[f for b in a['positive'] for f in b['frames']]
        self.assertEqual(len(frames),len(set(frames)))

    def test_no_cross_clock_gap(self):
        t,r,c,m,y=self.example();t[20:]+=.2
        a=event_bags(t,np.array([19,20]),c,m,np.zeros(len(t)))
        self.assertTrue(max(a['positive'][0]['frames'])<20)
        self.assertTrue(min(a['positive'][1]['frames'])>=20)
        for b in a['negative']:self.assertFalse(min(b)<20<=max(b))

    def test_negative_bags_are_clear_contiguous_and_short(self):
        t,r,c,m,y=self.example();m[8]=False
        a=event_bags(t,r,c,m,y)
        for b in a['negative']:
            self.assertTrue((y[b]<1e-4).all())
            self.assertTrue((np.diff(b)==1).all())
            self.assertLess(t[b[-1]]-t[b[0]],.22+1e-9)
        pos={f for b in a['positive'] for f in b['frames']}
        self.assertFalse(pos.intersection(f for b in a['negative'] for f in b))

    def test_no_references_and_empty_candidates(self):
        t,r,c,m,y=self.example()
        a=event_bags(t,np.array([],dtype=int),c,m,np.zeros(len(t)))
        self.assertEqual(a['positive'],[]);self.assertTrue(a['negative'])
        a=event_bags(t,r,np.zeros_like(c),m,y)
        self.assertEqual(a,dict(positive=[],negative=[],unrepresented_references=r.tolist()))

    def test_maximum_and_padding_gradient(self):
        z=torch.tensor([[1.,-2.,100.],[0.,2.,100.]],requires_grad=True)
        mask=torch.tensor([[True,True,False],[True,True,False]])
        y=torch.tensor([1.,0.]);w=torch.tensor([4.,1.])
        loss=weighted_peak_bce(z,mask,y,w)
        expected=(4*torch.nn.functional.softplus(torch.tensor(-1.))+torch.nn.functional.softplus(torch.tensor(2.)))/5
        torch.testing.assert_close(loss,expected);loss.backward()
        self.assertLess(z.grad[0,0],0);self.assertGreater(z.grad[1,1],0)
        self.assertEqual(z.grad[0,1],0);self.assertEqual(z.grad[1,0],0)
        self.assertTrue((z.grad[:,2]==0).all())

    def test_bag_loss_permutation_and_duplicate_weight(self):
        z=torch.tensor([[1.,2.],[3.,4.]]);m=torch.ones_like(z,dtype=torch.bool)
        y=torch.tensor([1.,0.]);w=torch.ones(2)
        a=weighted_peak_bce(z,m,y,w)
        torch.testing.assert_close(a,weighted_peak_bce(z.flip((0,1)),m,y.flip(0),w))
        torch.testing.assert_close(a,weighted_peak_bce(z.repeat((2,1)),m.repeat((2,1)),y.repeat(2),w.repeat(2)))

    def test_bad_inputs(self):
        t,r,c,m,y=self.example()
        for args in ((t,np.array([15,15]),c,m,y),(t,r,c.astype(int),m,y),(t,r,c,m,y*2)):
            with self.assertRaises(ValueError):event_bags(*args)
        with self.assertRaises(ValueError):
            weighted_peak_bce(torch.zeros(1,2),torch.zeros(1,2,dtype=torch.bool),torch.ones(1),torch.ones(1))


if __name__=='__main__':unittest.main()
