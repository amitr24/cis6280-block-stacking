"""Two independent c128 interventions for stalls after a placement."""
from collections import deque

import torch

from .linear_probe import ProbeAgent


def retry_goal(reference, index, count):
    """Choose the nearest earlier empty-hand reference with the current stack."""
    for target in range(index - 1, max(-1, index - 6), -1):
        held, boxes = reference[target]
        if held < .35 and abs(boxes - count) < .6:
            return target
    return None


def preservation_cost(score, forecast, count):
    """Bound changes to alpha50 using two-block forecasts in the first eight blocks."""
    finite = score.isfinite() & forecast.isfinite().all(dim=(1, 2))
    if not bool(finite.any()):
        return score
    valid_score = score[finite]
    spread = torch.quantile(valid_score, .75) - torch.quantile(valid_score, .25)
    boxes = forecast[:, :8, 1].clamp(0, 4).unfold(1, 2, 1).mean(-1)
    holding = forecast[:, :8, 0].clamp(0, 1).unfold(1, 2, 1).mean(-1)
    loss = (count - boxes.min(dim=1).values).clamp(0, 1)
    placed_and_released = ((boxes - count).clamp(0, 1) * (1 - holding)).max(dim=1).values
    adjustment = spread * (.08 * loss - .02 * placed_and_released)
    return torch.where(finite, score + adjustment, score)


class StallFixAgent(ProbeAgent):
    def __init__(self, *args, stall_fix, **kwargs):
        if stall_fix not in ('grasp_retry', 'preservation'):
            raise ValueError(f'Unknown stall fix {stall_fix}')
        self.stall_fix = stall_fix
        super().__init__(*args, **kwargs)

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.observed_task = deque(maxlen=4)
        self.reference = None
        if self.goals is not None and self.stall_fix == 'grasp_retry':
            self.reference = self.probe(self.goals).tolist()
        self.best_distance = float('inf')
        self.stalled_blocks = 0
        self.retry_left = 0
        self.resume_index = None
        self.cooldown = 0
        self.diagnostics.update(grasp_retries=0, retries_with_hold=0, preservation_decisions=0)

    def goal_index(self, z):
        self.observed_task.append(self.probe(z).tolist())
        if self.stall_fix == 'preservation':
            return super().goal_index(z)
        self.cooldown = max(0, self.cooldown - 1)
        if self.resume_index is not None:
            recent = list(self.observed_task)[-3:]
            grasped = len(recent) == 3 and all(holding >= .6 for holding, _ in recent)
            if self.retry_left > 0 and not grasped:
                self.retry_left -= 1
                return self.index
            self.diagnostics['retries_with_hold'] += int(grasped)
            self.index = self.resume_index
            self.resume_index = None
            self.cooldown = 48
            self.best_distance = float('inf')
            self.stalled_blocks = 0
            return self.index

        previous = self.index
        super().goal_index(z)
        distance = float((z - self.goals[self.index]).square().sum())
        if self.index != previous or distance < .98 * self.best_distance:
            self.stalled_blocks = 0
            self.best_distance = distance
        else:
            self.stalled_blocks += 1
        if self.cooldown or self.stalled_blocks < 48 or len(self.observed_task) < 4:
            return self.index
        if not all(holding < .2 for holding, _ in self.observed_task):
            return self.index
        counts = [round(boxes) for _, boxes in self.observed_task]
        count = counts[-1]
        if count < 1 or any(boxes != count for boxes in counts):
            return self.index
        target_holding, target_count = self.reference[self.index]
        if target_holding < .6 and target_count < count + .75:
            return self.index
        earlier = retry_goal(self.reference, self.index, count)
        if earlier is not None:
            self.resume_index, self.index = self.index, earlier
            self.retry_left = 31
            self.diagnostics['grasp_retries'] += 1
        return self.index

    def adjust_score(self, score, pred):
        if self.stall_fix != 'preservation' or len(self.observed_task) < 4:
            return score
        counts = [round(boxes) for _, boxes in self.observed_task]
        count = counts[-1]
        if count < 1 or any(boxes != count for boxes in counts):
            return score
        self.diagnostics['preservation_decisions'] += 1
        return preservation_cost(score, self.probe(pred[:, :8]), count)
