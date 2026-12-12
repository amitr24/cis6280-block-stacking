"""Planner additions aimed at stalls, on top of the notebook's TournamentAgent. Inference only:
inputs are the RGB frame, the supplied subgoals, the RNG and the agent's own actions.

goal_sel='window'  localise against the subgoal sequence: find the subgoal nearest to the current
                   latent within [pos-back, pos+fwd], and aim `lead` subgoals past it. Unlike the
                   official rule this can step over a subgoal it never matched, or go back to one.
stall_mode         what to do after `patience` blocks without reaching a new furthest subgoal:
  'random'         execute `stall_execute` blocks of one unscored policy sample, then plan again
  'commit'         keep scoring, but execute `stall_execute` blocks of the chosen plan
  'motion'         reward predicted latent change (weight `beta`), so "stay put" stops winning
  'skip'           move on to the next subgoal (goal_sel='base' only)
Also feeds the commanded-state input to policies trained with it.
"""
import torch
from assignment.training.planning.refined_agent import TournamentAgent


class _WithState:
    """Policy wrapper adding the agent's history/state inputs to every call."""
    def __init__(self, policy, agent):
        self._p, self._a, self.cfg = policy, agent, policy.cfg

    def __call__(self, z, x, t):
        return self._p(z, x, t, self._a._extra(len(z)))

    def sample(self, z, steps=None, n_steps=10, lag=0, generator=None, extra=None):
        return self._p.sample(z, steps, n_steps, lag, generator, self._a._extra(len(z)))


class SweepAgent(TournamentAgent):
    def __init__(self, *args, goal_sel='base', back=0, fwd=3, lead=1,
                 stall_mode=None, patience_blocks=48, stall_execute=16, beta=.5, **kw):
        super().__init__(*args, **kw)
        assert goal_sel in ('base', 'window') and stall_mode in (None, 'random', 'commit', 'motion', 'skip')
        assert not (stall_mode == 'skip' and goal_sel == 'window')
        self.goal_sel, self.back, self.fwd, self.lead = goal_sel, back, fwd, lead
        self.stall_mode, self.patience_blocks = stall_mode, patience_blocks
        self.stall_execute, self.beta = min(stall_execute, self.generate), beta
        if getattr(self.policy.cfg, 'state', False) or getattr(self.policy.cfg, 'history', 0):
            assert not self.beam, 'beam suffixes would need the imagined state'
            self.policy = _WithState(self.policy, self)

    def reset(self, *args, **kw):
        super().reset(*args, **kw)
        self.pos, self.furthest, self.since, self.stalls, self._motion = 0, 0, 0, 0, False

    def goal_index(self, z):
        if self.goal_sel == 'window':
            lo, hi = max(0, self.pos-self.back), min(len(self.goals)-1, self.pos+self.fwd)
            self.pos = lo+int((self.goals[lo:hi+1]-z).square().sum(-1).argmin())
            new = min(self.pos+self.lead, len(self.goals)-1)
            if new != self.index:
                self.index, self.previous = new, None
        else:
            super().goal_index(z)
            if self.stall_mode == 'skip' and self.since >= self.patience_blocks and self.index+1 < len(self.goals):
                self.index += 1
                self.previous = None
                self.stalls += 1
        if self.index > self.furthest:
            self.furthest, self.since = self.index, 0
        else:
            self.since += 1
        return self.index

    def objective(self, pred, goal):
        score = super().objective(pred, goal)
        if self._motion:
            score = score-self.beta*(pred[:, -1]-self.frames[-1]).square().sum(-1)
        return score

    def step(self, frame):
        stalled = self.stall_mode in ('random', 'commit', 'motion') and self.since >= self.patience_blocks
        saved = None
        if stalled and not self.queue:
            self.stalls += 1
            if self.stall_mode == 'motion':
                self._motion = True
            else:
                keys = ('execute', 'candidates', 'restarts', 'refine', 'cem_iters', 'beam', 'denoise', 'grad', 'robust', 'warm')
                saved = {k: getattr(self, k) for k in keys}
                self.execute = self.stall_execute
                if self.stall_mode == 'random':
                    self.candidates = self.restarts = 1
                    self.refine = self.cem_iters = self.beam = self.denoise = self.grad = self.robust = 0
                    self.warm = False
        try:
            block = super().step(frame)
        finally:
            self._motion = False
            if saved:
                for k, v in saved.items():
                    setattr(self, k, v)
                self.since = 0          # a full patience window of normal planning before the next burst
        self._record(block)
        return block
