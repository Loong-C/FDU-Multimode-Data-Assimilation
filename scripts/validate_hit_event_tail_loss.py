"""Difficult-event selection, stable ties, weights and gradient isolation."""
import math,unittest
import torch
from scripts.hit_event_training import weighted_peak_bce
from scripts.hit_event_tail_loss import weighted_tail_peak_bce


class EventTailLossTests(unittest.TestCase):
    def test_full_fraction_preserves_mean_value_and_gradient_exactly(self):
        x=torch.tensor([[-2.,-3.],[1.,4.]],requires_grad=True)
        valid=torch.ones_like(x,dtype=torch.bool);targets=torch.tensor([1.,0.]);weights=torch.tensor([1.,4.])
        mean=weighted_peak_bce(x,valid,targets,weights);tail=weighted_tail_peak_bce(x,valid,targets,weights,fraction=1.)
        self.assertTrue(torch.equal(mean,tail))
        self.assertTrue(torch.equal(torch.autograd.grad(mean,x,retain_graph=True)[0],torch.autograd.grad(tail,x)[0]))

    def test_hard_positive_groups_receive_only_valid_peak_gradients(self):
        x=torch.tensor([[-4.,99.],[2.,99.],[-1.,99.],[1.,99.]],requires_grad=True)
        valid=torch.tensor([[True,False]]*4);weights=torch.tensor([1.,10.,3.,2.])
        value=weighted_tail_peak_bce(x,valid,torch.ones(4),weights,fraction=.5)
        expected=(math.log1p(math.exp(4))+3*math.log1p(math.exp(1)))/4
        self.assertAlmostEqual(float(value.detach()),expected,places=6)
        gradient=torch.autograd.grad(value,x)[0]
        self.assertEqual(torch.nonzero(gradient).tolist(),[[0,0],[2,0]])
        self.assertTrue((gradient[[0,2],0]<0).all())

    def test_hard_negative_uses_highest_candidate_in_hardest_group(self):
        x=torch.tensor([[1.,3.],[-2.,-1.],[0.,2.]],requires_grad=True)
        value=weighted_tail_peak_bce(x,torch.ones_like(x,dtype=torch.bool),torch.zeros(3),torch.ones(3),fraction=.3)
        self.assertAlmostEqual(float(value.detach()),math.log1p(math.exp(3)),places=6)
        self.assertEqual(torch.nonzero(torch.autograd.grad(value,x)[0]).tolist(),[[0,1]])

    def test_equal_loss_selection_uses_stable_sample_order(self):
        x=torch.zeros((4,1),requires_grad=True)
        value=weighted_tail_peak_bce(x,torch.ones_like(x,dtype=torch.bool),torch.ones(4),torch.ones(4),fraction=.25)
        self.assertEqual(torch.nonzero(torch.autograd.grad(value,x)[0]).tolist(),[[0,0]])

    def test_padded_nan_does_not_change_loss_or_gradient(self):
        x=torch.tensor([[-2.,float('nan')],[1.,float('nan')]],requires_grad=True);valid=torch.tensor([[True,False]]*2)
        value=weighted_tail_peak_bce(x,valid,torch.ones(2),torch.ones(2),fraction=.5)
        self.assertTrue(torch.isfinite(value))
        gradient=torch.autograd.grad(value,x)[0]
        self.assertTrue(torch.isfinite(gradient).all());self.assertEqual(gradient[:,1].tolist(),[0.,0.])

    def test_source_weight_does_not_determine_difficulty(self):
        x=torch.tensor([[-4.],[-1.]],requires_grad=True)
        value=weighted_tail_peak_bce(x,torch.ones_like(x,dtype=torch.bool),torch.ones(2),torch.tensor([1.,100.]),fraction=.5)
        self.assertEqual(torch.nonzero(torch.autograd.grad(value,x)[0]).tolist(),[[0,0]])

    def test_invalid_fraction_is_rejected(self):
        for fraction in (0.,-.1,1.01,float('nan'),float('inf')):
            with self.subTest(fraction=fraction),self.assertRaises(ValueError):
                weighted_tail_peak_bce(torch.zeros((1,1)),torch.ones((1,1),dtype=torch.bool),torch.ones(1),torch.ones(1),fraction=fraction)

    def test_original_group_validation_is_preserved(self):
        x=torch.zeros((2,2));valid=torch.ones_like(x,dtype=torch.bool)
        for targets,weights,mask in ((torch.tensor([1.,.5]),torch.ones(2),valid),(torch.ones(2),torch.tensor([1.,0.]),valid),
                                    (torch.ones(2),torch.ones(2),torch.zeros_like(valid))):
            with self.assertRaises(ValueError):weighted_tail_peak_bce(x,mask,targets,weights)


if __name__=='__main__':unittest.main()
