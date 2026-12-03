"""Analytic values/gradients and padding semantics for targeted context losses."""
import unittest
import numpy as np
import torch

from scripts.hit_context_objectives import binary_probability_kl, offset_preservation_loss
from scripts.hit_context_distillation import distillation_loss


class ContextObjectiveTests(unittest.TestCase):
    def test_hit_kl_matches_independent_bernoulli_formula_and_gradient(self):
        z=torch.tensor([[1.2,-.8,2.5,4.]],dtype=torch.float64,requires_grad=True)
        q=torch.tensor([[1.,0.,.6,.1]],dtype=torch.float64,requires_grad=True)
        mask=torch.tensor([[1.,1.,1.,0.]],dtype=torch.float64)
        loss=binary_probability_kl(z,q,mask);p=1/(1+np.exp(-z.detach().numpy()[0,:3]));target=q.detach().numpy()[0,:3]
        expected=sum((a*np.log(a/b) if a else 0)+((1-a)*np.log((1-a)/(1-b)) if a!=1 else 0) for a,b in zip(target,p))/3
        self.assertAlmostEqual(loss.item(),expected,places=12)
        loss.backward();np.testing.assert_allclose(z.grad.numpy()[0,:3],(p-target)/3,atol=1e-14)
        self.assertEqual(z.grad[0,3],0);self.assertIsNone(q.grad)

    def test_four_individual_heads_average_to_existing_loss(self):
        z=torch.tensor([[[.1,.5,-.7,2.],[-2.,.3,.4,-.1]]],dtype=torch.float64,requires_grad=True)
        q=torch.tensor([[[.2,.8,.4,.9],[.3,.7,.1,.2]]],dtype=torch.float64);mask=torch.ones(1,2,dtype=torch.float64)
        old=distillation_loss(z,q,mask);separate=sum(binary_probability_kl(z[:,:,j],q[:,:,j],mask) for j in range(4))/4
        torch.testing.assert_close(old,separate,rtol=1e-14,atol=1e-14)
        g1=torch.autograd.grad(old,z,retain_graph=True)[0];g2=torch.autograd.grad(separate,z)[0]
        torch.testing.assert_close(g1,g2,rtol=1e-14,atol=1e-14)

    def test_offset_physical_units_value_and_gradient(self):
        z=torch.tensor([[.2,-.7,.4]],dtype=torch.float64,requires_grad=True)
        teacher=torch.tensor([[.010,-.020,.030]],dtype=torch.float64,requires_grad=True)
        mask=torch.tensor([[1.,1.,0.]],dtype=torch.float64)
        loss=offset_preservation_loss(z,teacher,mask)
        x=z.detach().numpy()[0,:2];difference=.08*np.tanh(x)-teacher.detach().numpy()[0,:2]
        self.assertAlmostEqual(loss.item(),float(np.mean((difference/.02)**2)),places=12)
        loss.backward();expected=2*difference*.08*(1-np.tanh(x)**2)/(.02**2*2)
        np.testing.assert_allclose(z.grad.numpy()[0,:2],expected,atol=1e-12)
        self.assertEqual(z.grad[0,2],0);self.assertIsNone(teacher.grad)

    def test_anchor_is_zero_at_parent_and_padding_is_inert(self):
        z=torch.tensor([[.2,-.4,1.1]],dtype=torch.float64,requires_grad=True)
        target=.08*torch.tanh(z.detach());mask=torch.tensor([[1.,0.,1.]],dtype=torch.float64)
        loss=offset_preservation_loss(z,target,mask);self.assertEqual(loss.item(),0);loss.backward();self.assertFalse(z.grad.any())
        a=offset_preservation_loss(torch.zeros(1,1),torch.full((1,1),.02),torch.ones(1,1))
        b=offset_preservation_loss(torch.tensor([[0.,10.]]),torch.tensor([[.02,-.08]]),torch.tensor([[1.,0.]]))
        self.assertEqual(a.item(),1);self.assertEqual(a,b)

    def test_empty_masks_and_replication(self):
        for objective,target in ((binary_probability_kl,.4),(offset_preservation_loss,.01)):
            z=torch.zeros(2,3,requires_grad=True);q=torch.full_like(z,target)
            zero=objective(z,q,torch.zeros_like(z));self.assertEqual(zero.item(),0);zero.backward();self.assertFalse(z.grad.any())
            one=objective(z[:1],q[:1],torch.ones_like(z[:1]));many=objective(z,q,torch.ones_like(z));self.assertAlmostEqual(one.item(),many.item(),places=6)

    def test_invalid_inputs_rejected(self):
        z=torch.zeros(2);q=torch.zeros(2);mask=torch.ones(2)
        for objective in (binary_probability_kl,offset_preservation_loss):
            for target,m in ((q[:1],mask),(q,torch.tensor([1.,.5])),(torch.full_like(q,float('nan')),mask)):
                with self.assertRaises(ValueError):objective(z,target,m)
        with self.assertRaises(ValueError):binary_probability_kl(z,torch.full_like(q,1.01),mask)
        with self.assertRaises(ValueError):offset_preservation_loss(z,torch.full_like(q,.081),mask)
        for scale in (0.,-1.,float('inf'),float('nan')):
            with self.assertRaises(ValueError):offset_preservation_loss(z,q,mask,scale_s=scale)


if __name__=='__main__':unittest.main()
