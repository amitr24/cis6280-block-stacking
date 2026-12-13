"""Exercise stall retry activation, return, and the bounded score change."""
from collections import deque
import unittest
from unittest.mock import patch

import torch

from .agent import ScoringAgent
from .stall_fix import StallFixAgent, preservation_cost, retry_goal


class StallFixTests(unittest.TestCase):
    def test_retry_uses_matching_earlier_empty_hand_goal(self):
        reference = [(0., 0.), (0., 1.), (.8, 1.), (.8, 2.)]
        self.assertEqual(retry_goal(reference, 3, 1), 1)
        self.assertIsNone(retry_goal(reference, 3, 3))

    def test_stall_triggers_retry_and_grasp_returns_to_original_goal(self):
        agent = object.__new__(StallFixAgent)
        agent.stall_fix = 'grasp_retry'
        agent.observed_task = deque([(0., 1.)] * 3, maxlen=4)
        agent.probe = lambda z: z
        agent.index, agent.resume_index, agent.cooldown = 2, None, 0
        agent.stalled_blocks, agent.best_distance = 47, .5
        agent.reference = [(0., 0.), (0., 1.), (.8, 1.)]
        agent.goals = torch.tensor(agent.reference)
        agent.diagnostics = dict(grasp_retries=0, retries_with_hold=0)
        with patch.object(ScoringAgent, 'goal_index', lambda self, z: self.index):
            self.assertEqual(agent.goal_index(torch.tensor([0., 1.])), 1)
            self.assertEqual(agent.resume_index, 2)
            for _ in range(2):
                self.assertEqual(agent.goal_index(torch.tensor([.8, 1.])), 1)
            self.assertEqual(agent.goal_index(torch.tensor([.8, 1.])), 2)
        self.assertEqual(agent.diagnostics, dict(grasp_retries=1, retries_with_hold=1))

    def test_preservation_changes_close_rankings_without_overriding_large_gaps(self):
        score = torch.tensor([0., .01, 1., 2.])
        forecast = torch.zeros(4, 8, 2)
        forecast[1, :, 1] = 1.
        forecast[2:, :, 1] = 2.
        ranked = preservation_cost(score, forecast, 1)
        self.assertEqual(int(ranked.argmin()), 1)
        self.assertLess(float((ranked - score).abs().max()), .1)
