"""Single-factor changes to the demo-trained top-two planner."""
import torch
from .linear_probe import LinearProbe
from .probe_refine import RefineAgent

ARMS = ('placement_grad', 'release_grad', 'future_value', 'robust', 'phase', 'allocate', 'carry_consistency')


class VariantAgent(RefineAgent):
    def __init__(self, *args, variant, value_state=None, **kw):
        assert variant in ARMS
        self.variant = variant
        super().__init__(*args, **kw)
        if variant == 'future_value':
            self.value = LinearProbe({k: torch.tensor(v, dtype=torch.float32)
                                      for k, v in value_state.items()}).to(self.device).eval()
        if variant == 'allocate':
            self.refinement_period = 2
            self.adaptive_step = True
            self.latency_limit = .34

    def reset(self, *args, **kw):
        super().reset(*args, **kw)
        self.last_carry = None
        self.diagnostics['variant_events'] = 0

    def objective(self, pred, goal):
        base = super().objective(pred, goal)
        if not (torch.is_grad_enabled() and self.variant in ('placement_grad', 'release_grad')
                and self.carry):
            return base
        # Differentiate only the proposal update. Preserve the original final ranking.
        obs = self.observed
        future = self.probe(pred[:, :4])
        hold = torch.sigmoid(8 * (future[..., 0] - .5))
        gain = torch.sigmoid(6 * (future[..., 1] - obs[1] - .5))
        stable = gain[:, :-1] * gain[:, 1:] * (1 - hold[:, 1:])
        loss = -.25 * stable.mean(1)
        if self.variant == 'release_grad':
            ready = self.release_probe(torch.cat((self.frames[-1].expand(len(pred), 1, -1),
                                                  pred[:, :3]), 1)).squeeze(-1)
            prior = torch.cat((obs[0].expand(len(pred), 1), hold[:, :-1]), 1)
            loss = loss + .15 * ((prior - hold).relu() * torch.sigmoid(8 * (.5 - ready))).sum(1)
        self.diagnostics['variant_events'] += 1
        return base + self.scale * loss

    def refine_pool(self, a, pred, goal):
        self.observed = self.probe(self.frames[-1])
        self.carry = bool(self.observed[0] >= .6)
        if self.variant in ('placement_grad', 'release_grad') and self.carry and self.calls % 4 == 0:
            self.scale = spread(super().objective(pred, goal))
        if self.variant == 'allocate':
            # Spend gradients on contact decisions, keeping actual calls for latency accounting.
            near = self.carry or bool(self.observed[0] >= .25)
            if not near or self.calls % 2:
                return a, pred
            self.diagnostics['variant_events'] += 1
        a, pred = super().refine_pool(a, pred, goal)
        self.actions = a
        return a, pred

    def adjust_score(self, score, pred):
        base = super().adjust_score(score, pred)
        v = self.variant
        if v in ('placement_grad', 'release_grad', 'allocate'):
            return base
        scale = spread(base)
        self.diagnostics['variant_events'] += 1
        if v == 'future_value':
            value = self.value(pred[:, :4]).squeeze(-1).clamp(0, 1).mean(1)
            return base - .18 * scale * value
        if v == 'phase':
            d = (pred - self.goals[self.index]).square().sum(-1)
            if self.carry:
                close = bool(self.release_probe(self.frames[-1])[0] >= .5)
                region = d[:, :4] if close else d[:, 3:8]
            else:
                region = d[:, :4] if self.observed[0] >= .25 else d[:, 7:]
            return base + .25 * (region.mean(1) - d[:, -1])
        if v == 'robust':
            ids = base.masked_fill(~base.isfinite(), torch.inf).topk(4, largest=False).indices
            a = self.actions[ids].repeat_interleave(4, 0)
            noise = torch.randn(a[:, :4].shape, device=a.device, generator=self.denoise_rng)
            mean = torch.as_tensor(self.a_mean, device=a.device)
            std = torch.as_tensor(self.a_std, device=a.device)
            a[:, :4] = (((a[:, :4] + .035 * noise) * std + mean).clamp(-1, 1) - mean) / std
            alt = super().adjust_score(None, self._rollout(a)).reshape(4, 4)
            self.diagnostics['candidates_scored'] += len(a)
            result = torch.full_like(base, torch.inf)
            risk = alt.std(1).nan_to_num(nan=float('inf'))
            result[ids] = base[ids] + .5 * risk
            return result if result.isfinite().any() else base
        assert v == 'carry_consistency'
        prev = self.last_carry
        self.last_carry = None
        if self.carry:
            if prev is not None and self.index == prev[0]:
                err = (self.frames[-1] - prev[1]).square().sum()
                if err <= prev[3]:
                    diff = (self.actions[:, :3] - prev[2]).square().mean((1, 2))
                    base = base + .06 * scale * (diff / diff.median().clamp_min(1e-6)).clamp_max(2)
                else:
                    self.diagnostics['variant_events'] -= 1
            else:
                self.diagnostics['variant_events'] -= 1
            best = base.masked_fill(~base.isfinite(), torch.inf).argmin()
            tolerance = (pred[:, 0] - self.frames[-1]).square().sum(-1).median()
            self.last_carry = (self.index, pred[best, 0].clone(), self.actions[best, 1:4].clone(), tolerance)
        else:
            self.diagnostics['variant_events'] -= 1
        return base


def spread(cost):
    finite = cost[cost.isfinite()]
    return (torch.quantile(finite, .75) - torch.quantile(finite, .25)).clamp_min(1e-6)
