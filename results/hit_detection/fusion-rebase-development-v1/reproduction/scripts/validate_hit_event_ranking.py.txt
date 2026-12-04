"""Native-clock isolation and loss behavior for local event ranking."""
import unittest
import numpy as np
import torch
from scripts.hit_event_training import event_bags
from scripts.hit_event_ranking import local_event_pairs, weighted_local_rank_loss


class LocalRankingTests(unittest.TestCase):
    def example(self, fps=30):
        t=np.arange(120)/fps;refs=np.array([20,60,100]);c=np.ones(len(t),bool);m=c.copy();p=np.arange(len(t))
        pos=event_bags(t,refs,c,m,np.zeros(len(t)),projected_frames=p)['positive']
        return t,refs,c,m,pos,p

    def test_native_clock_translation_and_safe_ownership(self):
        for fps in (25,30,60):
            t,r,c,m,pos,p=self.example(fps)
            actual=local_event_pairs(t,r,c,m,pos,p)
            self.assertEqual(actual,local_event_pairs(t+1500,r,c,m,pos,p))
            self.assertEqual(len(actual['pairs']),3)
            used={f for b in pos for f in b['frames']}
            for b in actual['pairs']:
                self.assertEqual(b['positive_frames'],next(x['frames'] for x in pos if x['reference_frame']==b['reference_frame']))
                for f in b['negative_frames']:
                    self.assertNotIn(f,used)
                    self.assertGreater(np.min(abs(t[r]-t[p[f]])),.1-1e-9)
                    self.assertLessEqual(abs(t[p[f]]-t[b['reference_frame']]),.35+1e-9)
                    self.assertEqual(r[np.argmin(abs(t[r]-t[p[f]]))],b['reference_frame'])

    def test_mask_and_clock_gap_do_not_supply_competitors(self):
        t,r,c,m,pos,p=self.example();m[64]=False;t[97:]+=.1
        pos=event_bags(t,r,c,m,np.zeros(len(t)),projected_frames=p)['positive']
        pairs=local_event_pairs(t,r,c,m,pos,p)['pairs']
        for b in pairs:
            all_frames=b['positive_frames']+b['negative_frames']
            self.assertTrue((c[all_frames]&m[all_frames]).all())
            if b['reference_frame']==60:self.assertLess(max(all_frames),64)
            if b['reference_frame']==100:self.assertGreaterEqual(min(all_frames),97)

    def test_projection_and_other_reference_guards(self):
        t,r,c,m,pos,p=self.example();p[26]=30;p[31]=60;p[32]=-1
        actual=local_event_pairs(t,r,c,m,pos,p)
        first=actual['pairs'][0]
        self.assertIn(26,first['negative_frames'])
        self.assertNotIn(31,first['negative_frames']);self.assertNotIn(32,first['negative_frames'])
        self.assertEqual(actual,local_event_pairs(t,r,c,m,pos,p.copy()))

    def test_tie_goes_to_earlier_reference(self):
        t=np.arange(31)/100;r=np.array([3,27]);c=np.ones(31,bool);p=np.arange(31)
        pos=event_bags(t,r,c,c,np.zeros(31),projected_frames=p)['positive']
        pairs=local_event_pairs(t,r,c,c,pos,p)['pairs']
        self.assertIn(15,pairs[0]['negative_frames']);self.assertNotIn(15,pairs[1]['negative_frames'])

    def test_explicit_departure_to_visual_mapping_preserves_positive_frames(self):
        t,r,c,m,pos,p=self.example();visual=r-1
        with self.assertRaises(ValueError):local_event_pairs(t,visual,c,m,pos,p)
        actual=local_event_pairs(t,visual,c,m,pos,p,positive_output_frames=visual)
        for b,original,anchor in zip(actual['pairs'],pos,visual):
            self.assertEqual(b['reference_frame'],original['reference_frame'])
            self.assertEqual(b['positive_frames'],original['frames'])
            self.assertEqual(b['output_reference_frame'],anchor)
            for f in b['negative_frames']:
                self.assertGreater(min(abs(t[visual]-t[p[f]])),.1-1e-9)
                self.assertEqual(visual[np.argmin(abs(t[visual]-t[p[f]]))],anchor)

    def test_no_safe_local_negative_and_empty_inputs(self):
        t=np.arange(7)/100;r=np.array([3]);c=np.ones(7,bool);p=np.arange(7)
        pos=event_bags(t,r,c,c,np.zeros(7),projected_frames=p)['positive']
        self.assertEqual(local_event_pairs(t,r,c,c,pos,p),dict(pairs=[],without_local_negative=[3],positive_bags_count=1))
        self.assertEqual(local_event_pairs(t,np.array([],int),c,c,[],p),dict(pairs=[],without_local_negative=[],positive_bags_count=0))

    def test_loss_gradient_padding_and_shift_invariance(self):
        pos=torch.tensor([[1.,-3.,100.],[2.,0.,100.]],requires_grad=True)
        neg=torch.tensor([[2.,-2.,100.],[0.,-4.,100.]],requires_grad=True)
        mask=torch.tensor([[True,True,False],[True,True,False]]);w=torch.tensor([4.,1.])
        loss=weighted_local_rank_loss(pos,mask,neg,mask,w)
        expected=(4*torch.nn.functional.softplus(torch.tensor(2.))+torch.nn.functional.softplus(torch.tensor(-1.)))/5
        torch.testing.assert_close(loss,expected)
        torch.testing.assert_close(loss,weighted_local_rank_loss(pos+8,mask,neg+8,mask,w))
        loss.backward()
        self.assertTrue((pos.grad[:,0]<0).all());self.assertTrue((neg.grad[:,0]>0).all())
        self.assertTrue((pos.grad[:,1:]==0).all());self.assertTrue((neg.grad[:,1:]==0).all())

    def test_bad_inputs(self):
        t,r,c,m,pos,p=self.example()
        for kwargs in ({'radius_s':.05},{'guard_s':float('nan')},{'radius_s':float('inf')}):
            with self.assertRaises(ValueError):local_event_pairs(t,r,c,m,pos,p,**kwargs)
        with self.assertRaises(ValueError):local_event_pairs(t,r,c,m,[dict(pos[0],reference_frame=21)],p)
        z=torch.zeros(2,3);mask=torch.ones_like(z,dtype=torch.bool)
        with self.assertRaises(ValueError):weighted_local_rank_loss(z,mask,z,mask,torch.ones(2),margin=-1)
        with self.assertRaises(ValueError):weighted_local_rank_loss(z,mask,z,torch.zeros_like(mask),torch.ones(2))


if __name__=='__main__':unittest.main()
