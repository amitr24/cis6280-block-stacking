"""Reachability requires observed proximity and sustained candidate support."""
import unittest

import torch

from .agent import reachable_next_goal


class ReachableGoalTests(unittest.TestCase):
    def test_requires_observed_and_predicted_support(self):
        current, next_goal = torch.tensor([0.]), torch.tensor([2.])
        frames = [torch.tensor([.6]), torch.tensor([.6])]
        predictions = torch.zeros(5, 16, 1)
        predictions[:4, 3:5] = 2.
        current_gap, next_gap = torch.tensor(1.), torch.tensor(4.)

        def reachable():
            return reachable_next_goal(frames, predictions, current, next_goal, current_gap, next_gap)

        self.assertTrue(reachable())
        frames[0] = torch.tensor([1.])
        self.assertFalse(reachable())
        frames[0] = frames[1]
        predictions[0, 4] = 0.
        self.assertFalse(reachable())
        predictions[0, 4] = 2.
        predictions[0, 8] = float('nan')
        self.assertFalse(reachable())
        predictions[0, 8] = 0.
        predictions[:, 3:5] = 0.
        predictions[:4, 8:10] = 2.
        self.assertFalse(reachable())
