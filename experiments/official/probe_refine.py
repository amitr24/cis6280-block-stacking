"""Frozen-weight probe costs with bounded action-only gradient refinement."""
import time
from pathlib import Path
import torch
from .agent import trajectory_cost
from .linear_probe import LinearProbe, ProbeAgent

ALPHA_REFINEMENTS = ('alpha_score', 'alpha_denoise', 'alpha_grad', 'alpha_grad_denoise')

class RefineAgent(ProbeAgent):
    def __init__(self,*a,refinement='cost',release_probe=None,adaptive_step=False,latency_limit=.28,
                 one_box_placement_weight=.02,two_box_placement_horizon=4,
                 two_box_placement_weight=.02,refine_candidates=2,**kw):
        super().__init__(*a,**kw)
        if refinement not in ('cost', 'grad', 'grad_denoise', 'denoise') + ALPHA_REFINEMENTS:
            raise ValueError(refinement)
        self.refinement=refinement
        self.adaptive_step = adaptive_step
        self.latency_limit = latency_limit
        if not 4 <= two_box_placement_horizon <= self.generate or not all(
            0 <= weight <= .1 for weight in (one_box_placement_weight, two_box_placement_weight)
        ):
            raise ValueError('Invalid placement scoring parameters')
        self.one_box_placement_weight = one_box_placement_weight
        self.two_box_placement_horizon = two_box_placement_horizon
        self.two_box_placement_weight = two_box_placement_weight
        if not 1 <= refine_candidates <= self.candidates:
            raise ValueError('Refinement candidate count must fit the proposal pool')
        self.refine_candidates = refine_candidates
        self.release_probe = None
        if release_probe:
            state = torch.load(Path(__file__).parent / release_probe, weights_only=True, map_location='cpu')
            self.release_probe = LinearProbe(state).to(self.device).eval()

        self.encoder.requires_grad_(False)
        self.policy.requires_grad_(False)
    def reset(self,*a,**kw):
        super().reset(*a,**kw)
        self.spent=0.; self.calls=0
        if getattr(self, 'candidates', None) == 128:
            # Denoising must not change the base proposal stream across ablations.
            seed = self.generator.initial_seed() ^ 0xD3A015E
            self.denoise_rng = torch.Generator(device=self.device).manual_seed(seed)
        else:
            self.denoise_rng = self.generator
        self.diagnostics.update(refinement_events=0,refinement_skipped=0, second_gradient_steps=0,
                                release_checks=0, one_box_placement_checks=0, two_box_placement_checks=0,
                                refinement_candidates=0)
    def step(self,frame):
        start=time.perf_counter()
        try: return super().step(frame)
        finally:
            if torch.cuda.is_available(): torch.cuda.synchronize()
            self.spent+=time.perf_counter()-start; self.calls+=1
    def objective(self,pred,goal):
        d=(pred-goal).square().sum(-1)
        if self.refinement in ALPHA_REFINEMENTS:
            return trajectory_cost(d, 'alpha')
        gap=self.gap[self.index].clamp_min(1e-5)
        # Smooth approximation to minimum; no candidate-dependent normalization.
        soft=-.1*torch.logsumexp(-d/gap/.1,dim=1)
        goal_cost=.5*d[:,-1]/gap+.5*soft
        cur=self.probe(self.frames[-1]); r=self.probe(pred)
        held=cur[0].clamp(0,1); count=cur[1].clamp(0,4)
        end=r[:,-4:,1].clamp(0,4).mean(1)
        gain=(end-count).clamp(0,1); loss=(count-end).clamp(0,1)
        grasp=r[:,:8,0].clamp(0,1).mean(1)
        return goal_cost-.25*gain+.5*loss-.1*(1-held)*grasp+.1*held*(1-grasp)*(1-gain)
    def adjust_score(self,score,pred):
        primary = self.objective(pred, self.goals[self.index])
        if self.release_probe is None:
            return primary
        observed = self.probe(self.frames[-1])
        if float(observed[0]) < .6:
            return primary
        finite = torch.isfinite(primary) & torch.isfinite(pred).all((1, 2))
        valid_cost = primary[finite]
        if not len(valid_cost):
            return primary
        spread = torch.quantile(valid_cost, .75) - torch.quantile(valid_cost, .25)
        self.diagnostics['release_checks'] += 1
        placement_horizon, placement_weight = 4, .02
        tune_one = self.one_box_placement_weight != .02
        tune_two = (self.two_box_placement_horizon, self.two_box_placement_weight) != (4, .02)
        if tune_one or tune_two:
            count = float(observed[1])
            if tune_one and .5 <= count < 1.5:
                placement_weight = self.one_box_placement_weight
                self.diagnostics['one_box_placement_checks'] += 1
            elif tune_two and 1.5 <= count < 2.5:
                placement_horizon = self.two_box_placement_horizon
                placement_weight = self.two_box_placement_weight
                self.diagnostics['two_box_placement_checks'] += 1
        future = self.probe(pred[:, :placement_horizon]).clamp_min(0)
        readiness = self.release_probe(pred[:, :4]).squeeze(-1).clamp(0, 1)
        ready_now = self.release_probe(self.frames[-1]).clamp(0, 1)
        prior_ready = torch.cat((ready_now.expand(len(pred), 1), readiness[:, :-1]), dim=1)
        holding = future[..., 0].clamp(0, 1)
        prior_hold = torch.cat((observed[0].clamp(0, 1).expand(len(pred), 1), holding[:, :3]), dim=1)
        release = (prior_hold - holding[:, :4]).clamp(0, 1)
        early = (release * (1 - prior_ready)).amax(1)
        gained = (future[..., 1] - observed[1]).clamp(0, 1)
        settled = torch.minimum(gained[:, 1:], gained[:, :-1]) * (1 - holding[:, 1:])
        penalty = .08 * early - placement_weight * settled.amax(1)
        return torch.where(finite, primary + spread * penalty, primary)

    def differentiable_rollout(self,a):
        n=len(a); hist=torch.stack(self.frames)[None].expand(n,-1,-1).float()
        past=self.executed[-(len(self.frames)-1):] if len(self.frames)>1 else []
        acts=torch.cat([torch.stack(past)[None].expand(n,-1,-1),a],1) if past else a
        act=self.encoder.action_encoder(acts.float())
        for _ in range(self.generate):
            window=hist[:,-self.encoder.cfg.context:]; first=hist.size(1)-window.size(1)
            pred=self.encoder.predict(window,act[:,first:first+window.size(1)])[:,-1:]
            hist=torch.cat((hist,pred),1)
        return hist[:,-self.generate:]
    def gradient_step(self, actions, goal, feasible):
        with torch.enable_grad():
            x = actions.detach().clone().requires_grad_(True)
            forecast = self.differentiable_rollout(x)
            gradient = torch.autograd.grad(self.objective(forecast, goal).sum(), x)[0]
            if not torch.isfinite(gradient).all():
                self.diagnostics['refinement_skipped'] += 1
                return None
            if self.refinement in ALPHA_REFINEMENTS:
                gradient[:, 4:] = 0
                rms_gradient = gradient[:, :4]
            else:
                rms_gradient = gradient
            rms = rms_gradient.square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-6)
            return feasible(actions - .025 * (gradient / rms).clamp(-4, 4)).detach()

    def needs_second_step(self, pred, costs, valid):
        observed = self.probe(self.frames[-1])
        if float(observed[0]) < .6:
            return False
        elite = costs[valid].topk(min(8, len(valid)), largest=False).indices
        predictions = self.probe(pred[valid[elite], :6])
        gained = predictions[..., 1] > observed[1] + .5
        release = predictions[..., 0] < .4
        places = (gained[:, :-1] & gained[:, 1:] & release[:, 1:]).any(dim=1)
        return not bool(places.all())

    def refinement_latency(self):
        return self.spent / self.calls

    def refine_pool(self,a,pred,goal):
        if self.refinement in ('cost', 'alpha_score') or self.calls % getattr(self, 'refinement_period', 4):
            return a, pred
        # Conservative rolling latency guard; eligibility is still decided by measured agent_s.
        if self.calls and self.refinement_latency() > self.latency_limit:
            self.diagnostics['refinement_skipped']+=1
            return a,pred
        costs = self.objective(pred, goal)
        valid = costs.isfinite().nonzero(as_tuple=True)[0]
        if not len(valid):
            return a, pred
        elite = costs[valid].topk(min(self.refine_candidates, len(valid)), largest=False).indices
        anchor = a[valid[elite]].detach()
        mean = torch.as_tensor(self.a_mean, device=self.device)
        std = torch.as_tensor(self.a_std, device=self.device)

        def feasible(actions):
            return ((actions * std + mean).clamp(-1, 1) - mean) / std

        variants = []
        trial = anchor
        if self.refinement in ('grad', 'grad_denoise', 'alpha_grad', 'alpha_grad_denoise'):
            trial = self.gradient_step(anchor, goal, feasible)
            if trial is None:
                return a, pred
            variants.append(trial)
            if self.adaptive_step and self.needs_second_step(pred, costs, valid):
                second = self.gradient_step(trial, goal, feasible)
                if second is not None:
                    variants.append(feasible(anchor + (second - anchor).clamp(-.1, .1)))
                    self.diagnostics['second_gradient_steps'] += 1
        if self.refinement in ('denoise', 'alpha_denoise', 'grad_denoise', 'alpha_grad_denoise'):
            ctx = [self.history[0]] * (self.policy.cfg.context - len(self.history)) + self.history
            z = torch.stack(ctx)[None].expand(len(trial), -1, -1)
            noise = torch.randn(trial.shape, device=self.device, generator=self.denoise_rng)
            x = .9 * trial + .1 * noise
            extra = self._extra(len(x))
            for t in (.1, .05):
                levels = torch.full(x.shape[:2], t, device=self.device)
                with self._autocast():
                    velocity = self.policy(z, x, levels, extra).float()
                x = x - .05 * velocity
            variants.append(feasible(anchor + (x - anchor).clamp(-.1, .1)))
        self.diagnostics['refinement_events'] += 1
        self.diagnostics['refinement_candidates'] += len(anchor)
        new = torch.cat(variants)
        out = self._rollout(new)
        self.diagnostics['candidates_scored'] += len(new)
        return torch.cat((a, new)), torch.cat((pred, out))
