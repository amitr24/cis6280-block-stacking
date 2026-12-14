"""Three separate changes to the frozen demo-probe top-two planner."""
import torch
from experiments.official.probe_refine import RefineAgent
from experiments.official.variants100 import VariantAgent, spread

TRIO = ('switch_two', 'line_search', 'diverse_memory')
COMPONENTS = ('diversity_only', 'memory_only', 'release_diverse_memory')


class TrioAgent(VariantAgent):
    def __init__(self, *args, experiment, **kwargs):
        assert experiment in TRIO + COMPONENTS
        self.experiment = experiment
        self.use_release = experiment == 'release_diverse_memory'
        self.use_memory = experiment in ('memory_only', 'diverse_memory') or self.use_release
        self.use_diversity = experiment in ('diversity_only', 'diverse_memory') or self.use_release
        super().__init__(*args, variant='release_grad', **kwargs)

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.two_steps = 0
        self.switched = False
        self.recent = []
        self.memory = None
        self.diagnostics.update(switch_at=-1, memory_events=0, release_updates=0, diversity_updates=0)

    def objective(self, pred, goal):
        if self.switched or self.use_release:
            if self.use_release and torch.is_grad_enabled() and self.carry:
                self.diagnostics['release_updates'] += 1
            return super().objective(pred, goal)
        return RefineAgent.objective(self, pred, goal)

    def refine_pool(self, a, pred, goal):
        self.observed = self.probe(self.frames[-1])
        self.carry = bool(self.observed[0] >= .6)
        if self.experiment == 'switch_two':
            self.two_steps = self.two_steps + 1 if self.observed[1] >= 1.5 else 0
            if not self.switched and self.two_steps >= 2:
                self.switched = True
                self.diagnostics['switch_at'] = self.calls
        if (self.switched or self.use_release) and self.carry and self.calls % 4 == 0:
            self.scale = spread(RefineAgent.objective(self, pred, goal))
        if self.use_memory:
            self.update_memory(goal)
        if self.use_diversity:
            self.pool, self.pool_pred = a, pred
        a, pred = RefineAgent.refine_pool(self, a, pred, goal)
        self.actions = a
        return a, pred

    def update_memory(self, goal):
        # Remember only executed actions from a stalled, empty-hand approach.
        self.memory = None
        if self.carry or not self.executed or (self.recent and self.recent[-1][0] != self.index):
            self.recent.clear()
            return
        gap = (self.frames[-1] - goal).square().sum()
        self.recent = (self.recent + [(self.index, gap, self.executed[-1])])[-9:]
        if len(self.recent) == 9:
            distances = torch.stack([x[1] for x in self.recent])
            if distances[1:].min() >= .92 * distances[0]:
                self.memory = torch.stack([x[2] for x in self.recent[1:]])
                self.diagnostics['memory_events'] += 1
                if self.experiment == 'memory_only':
                    self.diagnostics['variant_events'] += 1

    def gradient_step(self, actions, goal, feasible):
        if self.experiment in ('switch_two', 'memory_only'):
            return super().gradient_step(actions, goal, feasible)
        self.diagnostics['variant_events'] += 1
        if self.experiment == 'line_search':
            # Expand before clipping so the five proposals use exactly one backward pass.
            def expand(trial):
                scales = trial.new_tensor([.005, .015, .025, .05, .075])[:, None, None, None]
                return feasible((actions + (trial - actions) * (scales / .025)).flatten(0, 1))
            return super().gradient_step(actions, goal, expand)
        # Two representatives from the best 16, weighted by original rank.
        self.diagnostics['diversity_updates'] += 1
        pool, pred = self.pool, self.pool_pred
        costs = self.objective(pred, goal)
        ids = costs.masked_fill(~costs.isfinite(), torch.inf).topk(16, largest=False).indices
        prefix = pool[ids, :4]
        distance = (prefix - actions[:1, :4]).square().mean((1, 2))
        quality = torch.linspace(1., .25, 16, device=pool.device)
        diversity = (distance * quality).masked_fill(~costs[ids].isfinite(), -1)
        second = pool[ids[diversity.argmax()]]
        return super().gradient_step(torch.stack((actions[0], second)), goal, feasible)

    def adjust_score(self, score, pred):
        base = RefineAgent.adjust_score(self, score, pred)
        if self.memory is None:
            return base
        diff = (self.actions[:, None, 0] - self.memory[None]).square().mean(-1).amin(1)
        similarity = torch.exp(-diff / diff.median().clamp_min(1e-6))
        return base + .10 * spread(base) * similarity

