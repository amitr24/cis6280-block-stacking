"""Schedule some refinement attempts using predicted placement outcomes."""
import os
from pathlib import Path

import torch

from .fixed_budget import FixedBudgetAgent


class PlacementBudgetAgent(FixedBudgetAgent):
    def __init__(self, *args, reserve, **kwargs):
        if reserve != 16:
            raise ValueError('This experiment reserves 16 attempts')
        self.reserve = reserve
        self.audit_path = Path(os.environ['PLACEMENT_OUT']) / f'triggers-{os.getpid()}.log'
        super().__init__(*args, budget=47, **kwargs)

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.reserved_used = 0

    def refinement_latency(self):
        if self.calls // 4 in self.refine_slots:
            return 0.0
        if not self.carry or self.reserved_used >= self.reserve:
            return float('inf')

        pred = self.pool_pred
        goal = self.goals[self.index]
        costs = self.objective(pred, goal)
        valid = torch.isfinite(costs).nonzero().flatten()
        if valid.numel() < 2:
            return float('inf')
        ids = valid[costs[valid].topk(min(16, len(valid)), largest=False).indices]
        elite = pred[ids, :4]
        outcome = self.probe(elite)
        ready = self.release_probe(elite).squeeze(-1).amax(dim=1) >= .5
        released = outcome[:, -1, 0] < .5
        gain = outcome[:, -1, 1] - self.observed[1] >= .25
        placement = ready & released & gain
        if not bool(placement.any() & (~placement).any()):
            return float('inf')
        self.reserved_used += 1
        with self.audit_path.open('a') as f:
            print(self.calls, file=f)
        return 0.0
