"""Expand the candidate batch during predicted third-box carries."""
import os
from pathlib import Path

from .placement_budget import PlacementBudgetAgent


class ThirdBoxAgent(PlacementBudgetAgent):
    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.expansions = 0

    def candidate_count(self, z):
        if self.expansions >= 48:
            return self.candidates
        observed = self.probe(z)
        eligible = (observed[0] >= .6) & (observed[1] >= 1.5) & (observed[1] < 2.5)
        if not bool(eligible):
            return self.candidates
        self.expansions += 1
        audit = Path(os.environ['PLACEMENT_OUT']) / f'wide-{os.getpid()}.log'
        with audit.open('a') as stream:
            print(self.calls, file=stream)
        return 192
