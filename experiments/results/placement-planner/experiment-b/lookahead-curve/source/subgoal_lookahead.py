"""Bounded lookahead bonus for the placement-triggered planner."""
import torch


class SubgoalLookahead:
    def adjust_score(self, score, pred):
        base = super().adjust_score(score, pred)
        if self.index + 1 >= len(self.goals) or pred.shape[1] < 2:
            return base
        current, following = self.goals[self.index:self.index + 2]
        gap = (following - current).square().sum().clamp_min(1e-6)
        current_gap = self.gap[self.index].clamp_min(1e-6)
        observed = self.frames[-1]
        if not bool((observed - current).square().sum() <= .75 * current_gap):
            return base

        reached = (pred[:, :-1] - current).square().sum(-1) <= .5 * current_gap
        after_current = reached.cumsum(dim=1) > 0
        following_distance = (pred[:, 1:] - following).square().sum(-1)
        best_following = following_distance.masked_fill(~after_current, torch.inf).amin(1)
        reference = (observed - following).square().sum()
        progress = ((reference - best_following) / gap).clamp(0, 1)
        valid = torch.isfinite(pred).all(dim=(1, 2))
        bonus = torch.where(valid, progress, torch.zeros_like(progress))
        return base - .10 * current_gap * bonus


from .placement_budget import PlacementBudgetAgent


class LookaheadPlacementAgent(SubgoalLookahead, PlacementBudgetAgent):
    pass

from .placement_ab import WiderPlacementAgent


class WiderLookaheadPlacementAgent(SubgoalLookahead, WiderPlacementAgent):
    pass
