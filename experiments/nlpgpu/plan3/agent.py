"""Frozen-model scoring ablations. No simulator imports or learned scoring function."""
import numpy as np
import torch
from assignment.training.planning.agent import GoalPlanningAgent
from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE


def trajectory_cost(d, mode='terminal', sustain=2):
    """d[n,t] is squared RAW latent distance, t=0 is predicted block 1."""
    if mode == 'terminal':
        return d[:, -1]
    if mode == 'alpha':
        return .5*d[:, -1]+.5*d.min(1).values
    if mode == 'sustain':
        return .5*d[:, -1]+.5*d.unfold(1, sustain, 1).mean(-1).min(1).values
    if mode in ('multi', 'multi_alpha'):
        w = d.new_tensor([.2, .3, .3, .2])
        v = (d[:, [3, 7, 11, 15]]*w).sum(1)
        return .5*v+.5*d.min(1).values if mode == 'multi_alpha' else v
    raise ValueError(mode)


def neighbor_cost(score, actions, weight=.5):
    """Mix own score and 3-nearest-prefix mean. Select an existing action, never average it.

    Prefix = first 4 blocks in standardized executed-action coordinates. Self excluded;
    no candidate-density bonus. This measures local score support, not calibrated uncertainty.
    """
    n = len(score)
    if n < 2:
        return score
    x = actions[:, :4].flatten(1).float()
    distances = torch.cdist(x, x).square()/x.shape[1]
    distances.fill_diagonal_(float('inf'))
    ids = distances.topk(min(3, n-1), largest=False).indices
    return (1-weight)*score+weight*score[ids].mean(1)


def lookahead_reward(d, next_dist, current_gap, next_scale):
    progress = (1-next_dist/next_scale.clamp_min(1e-5)).clamp(0, 1)
    gate = (1-d[:, :-1]/(.25*current_gap.clamp_min(1e-5))).clamp(0, 1).cummax(1).values
    return (gate*progress[:, 1:]).max(1).values


def supported_selection(score, actions, previous=None, mode='', fraction=.1):
    """Choose a near-best existing proposal; never average distinct grasp modes.

    Eligibility is within 10% of the population interquartile score range of
    the best score. Continuity compares the first four blocks to the shifted
    prior plan; support uses three nearest prefixes from the full valid pool.
    Neither measure is a calibrated uncertainty estimate or full BID.
    """
    if mode not in ('coherence', 'support'):
        raise ValueError(mode)
    spread = torch.quantile(score.float(), .75)-torch.quantile(score.float(), .25)
    eligible = score <= score.min()+fraction*spread
    if mode == 'coherence':
        if previous is None:
            return int(score.argmin())
        secondary = (actions[:, :4]-previous[None, 1:5]).square().mean((1, 2))
    else:
        secondary = neighbor_cost(score, actions, weight=1.)
    secondary = secondary.masked_fill(~eligible, float('inf'))
    return int(secondary.argmin())


def reachable_next_goal(observations, predictions, current_goal, next_goal, current_gap, next_gap):
    """Require two nearby observations and four plans reaching the next goal early."""
    if len(observations) < 2:
        return False
    observed = torch.stack(observations[-2:])
    current_distance = (observed - current_goal).square().sum(-1)
    if not bool((current_distance <= .5 * current_gap).all()):
        return False
    next_distance = (observed[-1] - next_goal).square().sum()
    threshold = torch.minimum(.5 * next_gap, .75 * next_distance)
    close = (predictions[:, :8] - next_goal).square().sum(-1) <= threshold
    sustained = (close[:, :-1] & close[:, 1:]).any(dim=1)
    valid = torch.isfinite(predictions).all(dim=(1, 2))
    return bool((sustained & valid).sum() >= 4)


class ScoringAgent(GoalPlanningAgent):
    def __init__(self, *a, mode='terminal', sustain=2, skip=0, clip=False, legacy_skip=False,
                 lookahead=0., consensus=0., context_risk=0., recover=False,
                 recovery_candidates=None, warm_start=False, regrasp=0, patience=40,
                 regrasp_skip=False, selection='', reachable=False, **kw):
        self.reachable = reachable
        super().__init__(*a, **kw)
        if self.generate != 16 or self.execute != 1 or self.candidates < 2:
            raise ValueError('round 3 freezes generate=16, execute=1 and requires >=2 candidates')
        if mode not in ('terminal', 'alpha', 'sustain', 'multi', 'multi_alpha') or not 1 <= sustain <= 16:
            raise ValueError('invalid scoring mode or sustain window')
        self.mode, self.sustain, self.skip, self.clip = mode, sustain, skip, clip
        self.legacy_skip = legacy_skip
        self.lookahead, self.consensus, self.context_risk = lookahead, consensus, context_risk
        self.recover = recover
        self.warm_start = warm_start
        if selection not in ('', 'coherence', 'support') or (selection and (warm_start or consensus)):
            raise ValueError('selection must be isolated from warm starts and consensus')
        self.selection = selection
        if reachable and (skip or regrasp or recover or lookahead or context_risk):
            raise ValueError('reachable goal selection requires an isolated goal policy')
        if regrasp < 0 or patience < 1 or (regrasp and (skip or recover)) or (regrasp_skip and not regrasp):
            raise ValueError('regrasp steps back on a stall and replaces skip/recover')
        self.regrasp, self.patience, self.regrasp_skip = regrasp, patience, regrasp_skip
        if recovery_candidates is not None and (not recover or recovery_candidates < self.candidates):
            raise ValueError('recovery candidates require recovery and cannot reduce the pool')
        self.recovery_candidates = recovery_candidates or self.candidates
        self.encoder.eval().requires_grad_(False)
        self.policy.eval().requires_grad_(False)

    def reset(self, *a, **kw):
        super().reset(*a, **kw)
        self.since = self.stalls = 0
        self.dwell = self.furthest = self.retries = 0
        self.goal_trace = []
        self.pending = None
        self.previous_plan = None
        self.progress_reference = None
        self.expected_approach = None
        self.missed_approach = 0
        self.no_progress = self.recovery_left = 0
        self.diagnostics = dict(decisions=0, rollouts=0, saturated_elements=0, action_elements=0,
                                proposed_saturated_elements=0, proposed_elements=0,
                                residual_n=0, residual_sum=0., discrepancy_n=0, discrepancy_sum=0.,
                                invalid_candidates=0)
        self.diagnostics.update(recovery_events=0, recovery_blocks=0, candidates_scored=0,
                                regrasp_events=0, regrasp_skips=0)
        if self.reachable:
            self.diagnostics['reachable_advances'] = 0

    def recovery_active(self, goal_distance, old_index):
        """Detect repeated missed approaches to the goal in observed latent space."""
        if self.progress_reference is None or self.index != old_index:
            self.progress_reference = goal_distance
            self.no_progress = self.missed_approach = self.recovery_left = 0
            return False
        if goal_distance < .97*self.progress_reference:
            self.progress_reference = goal_distance
            self.no_progress = self.missed_approach = self.recovery_left = 0
            return False
        self.no_progress += 1
        if self.expected_approach is not None:
            self.missed_approach += int(goal_distance >= .99*self.expected_approach)
        if not self.recovery_left and (
            (self.no_progress >= 32 and self.missed_approach >= 2) or self.no_progress >= 64
        ):
            self.recovery_left = 8
            self.no_progress = self.missed_approach = 0
            self.diagnostics['recovery_events'] += 1
        if self.recovery_left:
            self.recovery_left -= 1
            self.diagnostics['recovery_blocks'] += 1
            return True
        return False

    def regrasp_index(self):
        """Move the subgoal after `patience` decisions without a change of subgoal.

        The official index only moves forward, so a missed grasp leaves the planner chasing
        "carry" images with an empty hand. At the furthest subgoal, step back `regrasp` subgoals
        (the supplied images are 80 steps apart and a box takes about 4.5 of them) so candidates
        are scored on returning to the box. If that earlier subgoal stalls too, resume from the
        furthest one. With regrasp_skip, every second stall at the same furthest subgoal moves
        one past it instead, in case the box was placed but the index did not notice.
        Uses only the index and decision count: no simulator state.
        """
        if self.index < self.furthest:
            self.index = self.furthest
            return
        self.retries += 1
        if self.regrasp_skip and self.retries % 2 == 0 and self.index+1 < len(self.goals):
            self.index += 1
            self.diagnostics['regrasp_skips'] += 1
        else:
            self.index = max(0, self.index-self.regrasp)
            self.diagnostics['regrasp_events'] += 1

    def goal_index(self, z):
        old = self.index
        super().goal_index(z)
        if self.regrasp:
            self.dwell = 0 if self.index != old else self.dwell+1
            if self.dwell >= self.patience:
                self.regrasp_index()
                self.dwell = 0
        if self.index > self.furthest:
            self.furthest, self.retries = self.index, 0
        # Reproduces skip48's counter convention, including its initial counter at 0.
        if self.skip and (self.legacy_skip or self.index == old) and self.since >= self.skip and self.index+1 < len(self.goals):
            self.index += 1
            self.stalls += 1
        self.since = 0 if self.index > old else self.since+1
        return self.index

    def adjust_candidates(self, a, mean, std):
        return a

    def refine_pool(self, actions, pred, goal):
        return actions, pred

    def adjust_score(self, score, pred):
        return score

    def _rollout(self, blocks, short=False):
        n = len(blocks)
        frames = self.frames[-1:] if short else self.frames
        past = self.executed[-(len(frames)-1):] if len(frames) > 1 else []
        acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
        with self._autocast():
            pred = self.encoder.rollout(torch.stack(frames)[None].expand(n, -1, -1),
                                        self.encoder.action_encoder(acts), self.generate)
        self.diagnostics['rollouts'] += 1
        return pred.float()

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('reset with frozen goals before step')
        z = self._encode(frame[None])[0]
        if self.pending is not None:
            forecast, eligible = self.pending
            err = float((z-forecast).square().sum())
            if np.isfinite(err):
                key = 'residual' if eligible else 'discrepancy'
                self.diagnostics[key+'_n'] += 1
                self.diagnostics[key+'_sum'] += err
        self.frames = (self.frames+[z])[-self.encoder.cfg.context:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        old_index = self.index
        goal = self.goals[self.goal_index(z)]
        self.goal_trace.append(self.index)
        observed_distance = float((z-goal).square().sum()) if self.recover else 0.
        recovering = self.recover and self.recovery_active(observed_distance, old_index)
        n = self.recovery_candidates if recovering else self.candidates
        ctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
        a = self.policy.sample(torch.stack(ctx)[None].expand(n, -1, -1),
                               self.generate, self.n_steps, self.lag, self.generator, self._extra(n))
        if self.warm_start and self.previous_plan is not None and old_index == self.index:
            shifted = torch.cat((self.previous_plan[1:], a[0, -1:]))
            a = torch.cat((a[:-1], shifted[None]))
        self.diagnostics['candidates_scored'] += n
        mean, std = torch.as_tensor(self.a_mean, device=self.device), torch.as_tensor(self.a_std, device=self.device)
        a = self.adjust_candidates(a, mean, std)
        raw = a*std+mean
        self.diagnostics['proposed_saturated_elements'] += int((raw.abs() > 1).sum())
        self.diagnostics['proposed_elements'] += raw.numel()
        if self.clip:
            a = (raw.clamp(-1, 1)-mean)/std
        pred = self._rollout(a)
        a, pred = self.refine_pool(a, pred, goal)
        if self.reachable and self.index == old_index and self.index + 1 < len(self.goals):
            next_index = self.index + 1
            next_goal = self.goals[next_index]
            if reachable_next_goal(self.frames, pred, goal, next_goal,
                                   self.gap[self.index], self.gap[next_index]):
                self.index = next_index
                self.goal_trace[-1] = next_index
                self.diagnostics['reachable_advances'] += 1
                goal = next_goal
        d = (pred-goal).square().sum(-1)
        score = self.adjust_score(trajectory_cost(d, self.mode, self.sustain), pred)
        if recovering:
            # Favor an approach that begins soon and persists across consecutive
            # predicted observations. Replan after the first block as usual.
            early = d[:, :4]
            score = .5*score+.5*early.unfold(1, 2, 1).mean(-1).min(1).values
        if self.lookahead and self.index+1 < len(self.goals):
            nxt = self.goals[self.index+1]
            # Credit strictly subsequent next-goal progress only after approaching current goal.
            current_gap = self.gap[self.index].clamp_min(1e-5)
            next_scale = (z-nxt).square().sum().clamp_min(1e-5)
            reward = lookahead_reward(d, (pred-nxt).square().sum(-1), current_gap, next_scale)
            score = score-self.lookahead*current_gap*reward  # bounded by lookahead*gap
        if self.context_risk and len(self.frames) > 1:
            # Intentional distinct context ablation, NOT duplicate evaluation of the same input.
            short = self._rollout(a, short=True)
            alternate = trajectory_cost((short-goal).square().sum(-1), self.mode, self.sustain)
            score = score+self.context_risk*(alternate-score).clamp_min(0)
            valid = torch.isfinite(short).all((1, 2))
        else:
            valid = torch.ones(len(a), dtype=torch.bool, device=self.device)
        valid &= torch.isfinite(a).all((1, 2)) & torch.isfinite(pred).all((1, 2)) & torch.isfinite(score)
        invalid_count = int((~valid).sum())
        self.diagnostics['invalid_candidates'] += invalid_count
        if invalid_count == len(a):
            raise FloatingPointError('all predicted candidates invalid; episode must be retried/reviewed')
        if self.consensus or self.selection:
            # Normalize only the valid actions used for prefix comparisons.
            ids = valid.nonzero()[:, 0]
            feasible = ((a[ids]*std+mean).clamp(-1, 1)-mean)/std
            if self.selection:
                previous = self.previous_plan if old_index == self.index else None
                best = int(ids[supported_selection(score[ids], feasible, previous, self.selection)])
            else:
                best = int(ids[neighbor_cost(score[ids], feasible, self.consensus).argmin()])
        else:
            best = int(score.masked_fill(~valid, float('inf')).argmin())
        if self.warm_start or self.selection == 'coherence':
            self.previous_plan = a[best].clone()
        selected_raw = (a[best, 0]*std+mean).cpu().numpy()
        clipped = np.clip(selected_raw, -1, 1)
        # WM one-step residual is eligible only if the predicted and deployed actions agree.
        saturated = int(np.count_nonzero(np.abs(selected_raw) > 1))
        self.pending = (pred[best, 0].clone(), saturated == 0)
        if self.recover:
            first_distance = float(d[best, 0])
            self.expected_approach = (
                observed_distance if saturated == 0 and first_distance < .95*observed_distance else None
            )
        self.diagnostics['saturated_elements'] += saturated
        self.diagnostics['action_elements'] += selected_raw.size
        self.diagnostics['decisions'] += 1
        self.last_distance = score
        block = clipped.reshape(STRIDE, RAW_ACTION_DIM)
        self._record(block)
        self.executed = (self.executed+[torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device)])[-self.encoder.cfg.context:]
        return block
