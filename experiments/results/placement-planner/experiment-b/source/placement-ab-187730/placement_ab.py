"""Widen gradient refinement while preserving the placement schedule."""
from .placement_budget import PlacementBudgetAgent


class WiderPlacementAgent(PlacementBudgetAgent):
    def __init__(self, *args, width, **kwargs):
        if width not in (4, 8):
            raise ValueError('Expected refinement width 4 or 8')
        self.ab_width = width
        super().__init__(*args, **kwargs)
