"""Gradient cost contracts independent of released weights; GPU smoke checks full path."""
import unittest
from types import SimpleNamespace
import torch
from .probe_refine import RefineAgent

class RefinementTests(unittest.TestCase):
    def agent(self):
        return SimpleNamespace(gap=torch.tensor([1.]),index=0,refinement='grad',frames=[torch.tensor([.8,1.])],probe=lambda z:z)
    def test_cost_has_finite_action_proxy_gradient(self):
        pred=torch.full((2,16,2),.5,requires_grad=True)
        v=RefineAgent.objective(self.agent(),pred,torch.zeros(2))
        grad=torch.autograd.grad(v.sum(),pred)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().sum()),0)
    def test_predicted_stack_loss_increases_cost_at_equal_goal_distance(self):
        agent=self.agent();agent.frames=[torch.tensor([1.,1.])]
        kept=torch.ones(1,16,2);lost=kept.clone();lost[:,:,1]=0
        # Equal goal distances by swapping the grasp and count coordinates.
        lost[:,:,0]=1;kept[:,:,0]=0
        goal=torch.zeros(2)
        self.assertGreater(float(RefineAgent.objective(agent,lost,goal)),float(RefineAgent.objective(agent,kept,goal)))
if __name__=='__main__':unittest.main()
