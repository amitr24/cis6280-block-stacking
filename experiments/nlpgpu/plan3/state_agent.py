"""Planner that chooses its subgoal, and optionally its score, from readable task state.

The latent distance to a subgoal image mostly measures hand pose, so the official planner follows
"carry" images with an empty hand. A small readout of the same frozen latent gives grasp state, boxes
stacked and distance to the nearest free box, for live frames, goal images and predicted futures.
  mode 'state':  choose the subgoal from state; score candidates exactly as alpha50_c64 does.
  mode 'value':  also score predicted outcomes (reach a box, hold it, keep and grow the stack).
  mode 'hybrid': also add wrist-nudged copies of policy samples while empty-handed and stuck.
  mode 'rescue': as 'state', but score only reaching a box while stuck (empty and far for `stuck` decisions).
  mode 'guard':  the plain planner, unchanged until stuck; then subgoal and score as in 'rescue'.
In an 8-episode pilot 'value' and 'hybrid' did worse: scoring outcomes all the time made the hand wait
beside boxes and release early, and nudges knocked boxes over. 'rescue' and 'guard' came from that.
Uses camera latents only. The readout is trained offline; see readout.py on permission.
"""
from pathlib import Path

import torch

from .agent import ScoringAgent
from .readout import load

NEAR_CM = 10.


class StateAgent(ScoringAgent):
    def __init__(self, *a, state='state', readout=None, readout_sha=None, stuck=12, nudged=24, **kw):
        super().__init__(*a, **kw)
        if state not in ('state', 'value', 'hybrid', 'rescue', 'guard') or self.regrasp or self.skip or self.recover:
            raise ValueError('state planner replaces regrasp, skip and recover')
        if not 0 <= nudged < self.candidates:
            raise ValueError('keep at least one unmodified policy sample')
        self.state_mode, self.stuck, self.nudged = state, stuck, nudged
        self.readout = load(Path(__file__).parent/readout, self.device, readout_sha)

    def reset(self, *a, **kw):
        super().reset(*a, **kw)
        self.counts, self.holds = [], []
        self.boxes, self.holding, self.box_dist, self.empty_far = 0, False, 0., 0
        self.state_trace = []
        self.diagnostics.update(nudged_decisions=0, empty_far_decisions=0, rescue_decisions=0)
        if self.goals is not None:
            r = {k: v.cpu() for k, v in self.readout(self.goals).items()}
            # The reference only adds boxes, so its count never decreases.
            self.goal_boxes = r['count'].round().long().cummax(0).values.tolist()
            self.goal_holds = (r['holding'] > .5).tolist()
            self.goal_dist = r['box_dist_cm'].tolist()

    def observe(self, z):
        r = {k: float(v) for k, v in self.readout(z).items()}
        self.counts = (self.counts+[r['count']])[-10:]
        self.holds = (self.holds+[r['holding']])[-2:]
        self.holding = sum(self.holds)/len(self.holds) > .5
        self.box_dist = r['box_dist_cm']
        median = lambda v: sorted(v)[len(v)//2]
        recent = round(median(self.counts[-4:]))
        if len(self.counts) >= 4 and recent > self.boxes:
            self.boxes, self.counts = recent, []  # readings from before the placement no longer count
        elif len(self.counts) == 10 and not self.holding and round(median(self.counts)) < self.boxes:
            self.boxes = round(median(self.counts))  # a box fell: require a longer, hands-free record
        far = not self.holding and self.box_dist > NEAR_CM
        self.empty_far = self.empty_far+1 if far else 0
        self.diagnostics['empty_far_decisions'] += int(far)

    def stage_goals(self):
        """(approach, first holding, last) subgoal indices for the next box."""
        last = len(self.goals)-1
        cycle = [i for i, n in enumerate(self.goal_boxes) if n == self.boxes]
        placed = next((i for i, n in enumerate(self.goal_boxes) if n > self.boxes), last)
        if not cycle:
            return placed, placed, placed
        held = [i for i in cycle if self.goal_holds[i]]
        grasp = held[0] if held else cycle[-1]
        before = [i for i in cycle if i < grasp and self.goal_dist[i] < 2*NEAR_CM]
        return (min(before, key=lambda i: self.goal_dist[i]) if before else grasp), grasp, max(placed, grasp)

    def rescuing(self):
        return self.state_mode in ('rescue', 'guard') and self.empty_far >= self.stuck

    def goal_index(self, z):
        self.observe(z)
        self.diagnostics['rescue_decisions'] += int(self.rescuing())
        if self.state_mode == 'guard' and not self.rescuing():
            self.state_trace.append([self.boxes, int(self.holding), round(self.box_dist, 1)])
            return super().goal_index(z)
        approach, grasp, end = self.stage_goals()
        if not self.holding:
            self.index = approach if self.box_dist > NEAR_CM else grasp
        else:
            self.index = min(max(self.index, grasp), end)
            while self.index < end and float((z-self.goals[self.index]).square().sum()) < self.tau*float(self.gap[self.index]):
                self.index += 1
        self.state_trace.append([self.boxes, int(self.holding), round(self.box_dist, 1)])
        return self.index

    def adjust_candidates(self, a, mean, std):
        self.nudge_active = self.state_mode == 'hybrid' and self.empty_far >= self.stuck and self.nudged > 0
        if not self.nudge_active:
            return a
        n, h, g = self.nudged, self.generate, self.generator
        self.diagnostics['nudged_decisions'] += 1
        rand = lambda *s: torch.rand(*s, device=self.device, generator=g)
        d = torch.randn(n, 1, 1, 3, device=self.device, generator=g)
        d = d/d.norm(dim=-1, keepdim=True).clamp_min(1e-6)*(.2+.8*rand(n, 1, 1, 1))
        length = 1+(rand(n, 1)*8).floor()
        on = (torch.arange(h, device=self.device)[None] < length).float()[:, :, None, None]
        raw = (a[-n:]*std+mean).reshape(n, h, 5, 25).clone()
        raw[..., :3] += d*on  # first three dims are wrist target steps
        a = a.clone()
        a[-n:] = ((raw.clamp(-1, 1).reshape(n, h, -1))-mean)/std
        return a

    def adjust_score(self, score, pred):
        if self.state_mode not in ('value', 'hybrid') and not self.rescuing():
            return score
        r = self.readout(pred)
        lost = (self.boxes-r['count'][:, -4:].mean(1)).clamp_min(0)
        gained = (r['count'][:, -4:].mean(1)-self.boxes).clamp(0, 1)
        if not self.holding:
            t = torch.arange(pred.shape[1], device=pred.device)
            reach = (r['box_dist_cm']+.4*t).min(1).values/10  # sooner is better: avoids putting it off
            hold = 0 if self.rescuing() else 2*r['holding'][:, -8:].mean(1)
            return reach-hold+3*lost+score/100
        dropped = (1-r['holding'].min(1).values)*(1-gained)
        return score/25+2*dropped-3*gained+3*lost
