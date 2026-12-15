"""Component ablations under an identical fixed refinement schedule."""
from .fixed_budget import FixedBudgetAgent
from .probe_refine import RefineAgent


class ComponentAblationAgent(FixedBudgetAgent):
    def __init__(self, *args, components, **kwargs):
        if components not in ('plain', 'diversity', 'memory'):
            raise ValueError(components)
        self.components = components
        super().__init__(*args, **kwargs)

    def gradient_step(self, actions, goal, feasible):
        if self.components == 'diversity':
            return super().gradient_step(actions, goal, feasible)
        return RefineAgent.gradient_step(self, actions, goal, feasible)

    def update_memory(self, goal):
        if self.components == 'memory':
            super().update_memory(goal)
