"""Planning-track agent. The official policy and world model are used as released and never updated.

Each decision: sample candidate plans from the policy, roll them out in the world model, and pick the lowest
  w_goal*goal + w_count*(-boxes) + w_prog*time_to_finish + cohere*distance_to_previous_plan
Every term is divided by its typical spread between candidates (running average over the episode),
so the weights are comparable. With only w_goal this ranks plans exactly as the official planner does.

temp      starting-noise scale when sampling the policy (<1 = plans closer to its most typical behaviour)
cohere    prefer plans that agree with the rest of the previously chosen plan
blend     average the chosen plan with near-identical, well-scored plans (less sampling jitter)
goal_sel='prog'  aim at the first subgoal that the scorer places later in the task than the current frame
"""
import numpy as np
import torch
from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent
from assignment.training.planning.sweep_agent import SweepAgent


class TracedBaseline(GoalPlanningAgent):
    """Official planner; only keeps the latents it already computed."""
    def reset(self, *a, **k):
        super().reset(*a, **k); self.trace = []

    def step(self, frame):
        block = super().step(frame); self.trace.append(self.frames[-1]); return block


class PlanAgent(SweepAgent):
    def __init__(self, *args, value=None, w_goal=1., w_count=0., w_prog=0., pess=0., val_tail=4,
                 cohere=0., cohere_decay=.8, blend=0, blend_width=.1, temp=1., goal_sel='base', margin=8, **kw):
        super().__init__(*args, goal_sel='base', **kw)
        assert self.stall_mode in (None, 'skip') and not (self.refine or self.cem_iters or self.beam or self.grad or self.robust)
        assert goal_sel in ('base', 'prog') and not (goal_sel == 'prog' and self.stall_mode)
        self.w = dict(goal=w_goal, count=w_count, prog=w_prog, cohere=cohere)
        self.pess, self.val_tail, self.cohere_decay = pess, val_tail, cohere_decay
        self.blend, self.blend_width, self.temp, self.goal_sel, self.margin = blend, blend_width, temp, goal_sel, margin
        self.value = None
        if w_count or w_prog or goal_sel == 'prog':
            from assignment.training.planning.value import load_value
            self.value = load_value(value, self.device)

    def reset(self, *args, **kw):
        super().reset(*args, **kw)
        self.trace, self.scale, self.recent = [], {}, []
        if self.goals is not None and self.goal_sel == 'prog':      # goals are None during construction
            g = self.value(self.goals, torch.zeros(len(self.goals), device=self.device))[1].mean(0)
            self.goal_ttg = torch.cummin(g, 0).values

    def goal_index(self, z):
        if self.goal_sel != 'prog':
            return super().goal_index(z)
        self.recent = (self.recent+[float(self.value(z[None], torch.zeros(1, device=self.device))[1].mean())])[-5:]
        ahead = (self.goal_ttg < float(np.median(self.recent))-self.margin).nonzero()
        self.index = int(ahead[0]) if len(ahead) else len(self.goals)-1
        return self.index

    def sample(self, ctx, n):
        """policy.sample with the starting noise scaled by temp (identical for temp=1)."""
        z = torch.stack(ctx)[None].expand(n, -1, -1)
        if self.temp == 1:
            return self.policy.sample(z, self.generate, self.n_steps, self.lag, self.generator)
        x = self.temp*torch.randn(n, self.generate, self.policy.cfg.action_dim, device=self.device, generator=self.generator)
        for s in range(self.n_steps):
            t = torch.full(x.shape[:2], 1-s/self.n_steps, device=self.device)
            x = x-self.policy(z, x, t).float()/self.n_steps
        return x

    def terms(self, a, goal):
        pred, out = self.rollout(a), {}
        if self.w['goal']:
            out['goal'] = self.objective(pred, goal)/self.gap[self.index].clamp_min(1e-5)
        if self.w['count'] or self.w['prog']:
            m = self.val_tail
            t = self.done_steps//STRIDE+torch.arange(self.generate-m+1, self.generate+1, device=self.device)
            c, g = self.value(pred[:, -m:], t.expand(len(a), m))
            c, g = -c.mean(-1), g.mean(-1)                # (K, N), lower is better
            out['count'], out['prog'] = c.mean(0)+self.pess*c.std(0), g.mean(0)+self.pess*g.std(0)
        if self.w['cohere']:
            if self.previous is None:
                out['cohere'] = torch.zeros(len(a), device=self.device)
            else:
                k = self.cohere_decay**torch.arange(self.generate, device=self.device)
                out['cohere'] = ((a-self.previous).square().mean(-1)*k).sum(-1)/k.sum()
        return {k: v for k, v in out.items() if self.w[k]}

    def score(self, a, goal, first=False):
        t = self.terms(a, goal)
        if first:                                          # scales stay fixed within a decision
            for k, v in t.items():
                s = float(v.std()) if len(v) > 1 else 0.
                if np.isfinite(s) and s > 0:
                    self.scale[k] = .9*self.scale[k]+.1*s if k in self.scale else s
        total = sum(self.w[k]*v/self.scale.get(k, 1.) for k, v in t.items())
        return torch.nan_to_num(total, nan=float('inf'), posinf=float('inf'), neginf=float('inf'))

    @torch.no_grad()
    def step(self, frame):
        z = self._encode(frame[None])[0]
        self.trace.append(z)
        self.frames = (self.frames+[z])[-self.encoder.cfg.context:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        keep = self.previous
        goal = self.goals[self.goal_index(z)]
        if self.w['cohere']:
            self.previous = keep                           # a new subgoal does not void the current plan
        if not self.queue:
            ctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            a = self.feasible(self.sample(ctx, self.candidates))
            if self.w['cohere'] and self.previous is not None:
                a = torch.cat([a, self.previous[None]])
            s = self.score(a, goal, first=True)
            if self.denoise:
                new = self.policy_redenoise(a[s.argsort()[:self.elites]], ctx)
                a, s = torch.cat([a, new]), torch.cat([s, self.score(new, goal)])
            best = a[s.argmin()]
            if self.blend:
                top = s.argsort()[:self.blend]
                d = (a[top]-best).square().mean(-1)[:, :4].mean(-1)     # agreement over the next 2 seconds
                w = torch.exp(-d/self.blend_width)*torch.exp(-(s[top]-s.min()))
                best = (w[:, None, None]*a[top]).sum(0)/w.sum()
            raw = np.clip(best[:self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
            self.previous = torch.cat([best[self.execute:], best[-1:].expand(self.execute, -1)])
        block = self.queue.pop(0)
        self.executed = (self.executed+[torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device)])[-self.encoder.cfg.context:]
        self._record(block)
        return block
