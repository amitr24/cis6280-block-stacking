"""Selection contracts: guard the primary score and never synthesize actions."""
import unittest
import torch
from .agent import supported_selection

class SelectionTests(unittest.TestCase):
    def test_continuity_cannot_override_a_large_primary_gap(self):
        a = torch.zeros(4, 16, 2)
        a[0] = 10
        score = torch.tensor([0., 1., 2., 3.])
        self.assertEqual(supported_selection(score, a, torch.zeros(16, 2), 'coherence'), 0)

    def test_near_tie_uses_shifted_plan_and_reset_uses_primary(self):
        a = torch.zeros(4, 16, 2)
        a[0] = 10
        score = torch.tensor([0., .01, 1., 2.])
        self.assertEqual(supported_selection(score, a, torch.zeros(16, 2), 'coherence'), 1)
        self.assertEqual(supported_selection(score, a, None, 'coherence'), 0)

    def test_probe_respects_primary_band(self):
        from types import SimpleNamespace
        from .linear_probe import ProbeAgent
        agent=SimpleNamespace(frames=[torch.tensor([0.,0.])],probe=lambda z:z)
        pred=torch.zeros(4,16,2)
        pred[1,:,1]=1
        pred[3,:,1]=4
        score=ProbeAgent.adjust_score(agent,torch.tensor([0.,.01,1.,2.]),pred)
        self.assertEqual(int(score.argmin()),1)
        self.assertTrue(torch.isinf(score[3]))

    def test_support_remains_in_primary_score_band(self):
        a = torch.randn(64, 16, 2)
        score = torch.linspace(0, 1, 64)
        idx = supported_selection(score, a, mode='support')
        self.assertLessEqual(float(score[idx]), .05+1e-6)

if __name__ == '__main__':
    unittest.main()
