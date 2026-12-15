"""Deterministic acceptance test on cached parent and gradient rollouts."""
import os
from pathlib import Path

import torch

from .placement_budget import PlacementBudgetAgent


class AcceptanceAgent(PlacementBudgetAgent):
    check_proposals = True

    def refine_pool(self, actions, pred, goal):
        pool, forecast = super().refine_pool(actions, pred, goal)
        n = len(actions)
        if len(pool) == n:
            return pool, forecast
        parents = self.parent_ids
        trials = pool[n:]
        next_pred = forecast[n:]
        assert len(trials) == len(parents) == 2
        improvement = self.objective(next_pred, goal) < self.objective(pred[parents], goal)
        # Largest per-block RMS departure in standardized action units.
        distance = (trials[:, :4] - actions[parents, :4]).square().mean(-1).sqrt().amax(-1)
        unstable = torch.zeros_like(improvement)
        if self.carry:
            before = self.probe(pred[parents, :4])
            after = self.probe(next_pred[:, :4])
            grasp_loss = (before[..., 0] - after[..., 0]).amax(1) > .10
            placement_gain = (after[:, -2:, 1].amin(1) - self.observed[1]) >= .25
            unstable = grasp_loss & ~placement_gain
        keep = improvement & (distance <= .04) & ~unstable
        mask = torch.cat((torch.ones(n, dtype=torch.bool, device=pool.device), keep))
        self.actions = pool[mask]
        with (Path(os.environ['PLACEMENT_OUT']) / f'accept-{os.getpid()}.log').open('a') as f:
            print(len(trials), int(keep.sum()), int((~improvement).sum()), int((distance > .04).sum()), int(unstable.sum()), file=f)
        return self.actions, forecast[mask]
