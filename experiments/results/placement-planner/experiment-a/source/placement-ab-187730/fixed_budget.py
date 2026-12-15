"""Development variant that spends a fixed number of refinement attempts."""
from .trio import TrioAgent


class FixedBudgetAgent(TrioAgent):
    def __init__(self, *args, budget, **kwargs):
        if not 1 <= budget <= 90:
            raise ValueError('Expected a budget of 1 to 90 attempts')
        super().__init__(*args, **kwargs)
        slots = range(1, 90)
        self.refine_slots = {0} | {
            slot for slot in slots
            if slot * (budget - 1) // 89 > (slot - 1) * (budget - 1) // 89
        }
        assert len(self.refine_slots) == budget

    def refinement_latency(self):
        # The inherited caller only checks every fourth decision.
        slot = self.calls // 4
        return 0.0 if slot in self.refine_slots else float('inf')
