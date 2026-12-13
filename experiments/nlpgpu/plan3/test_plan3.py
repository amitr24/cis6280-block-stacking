"""CPU contract tests, deliberately independent of MuJoCo and released weights."""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch

from .agent import ScoringAgent, trajectory_cost, neighbor_cost, lookahead_reward
from . import run as R
from .configs import CONFIGS
from .state_agent import StateAgent
from assignment.training.planning.agent import GoalPlanningAgent


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = SimpleNamespace(horizon=16, context=2, action_dim=125, history=0, state=False)

    def sample(self, z, steps, n_steps, lag, generator, extra=None):
        return torch.randn(len(z), steps, 125, generator=generator)+.01*z[:, -1, :1, None]


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = SimpleNamespace(context=3)
        self.calls = 0
        self.inputs = []

    def encode(self, x):
        v = x.float().mean(tuple(range(2, x.ndim)))
        return torch.stack([v/255, v/128, v/64], -1)

    def action_encoder(self, a):
        return a

    def rollout(self, frames, acts, steps):
        self.calls += 1
        self.inputs.append((frames.clone(), acts.clone()))
        hist = frames.clone()
        for _ in range(steps):
            c = min(hist.shape[1], 3)
            start = hist.shape[1]-c
            next_z = hist[:, -c:].mean(1)+.15*acts[:, start:start+c, :3].mean(1)
            hist = torch.cat([hist, next_z[:, None]], 1)
        return hist[:, -steps:]


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.checkpoint = self.root/'dummy.pt'
        self.checkpoint.write_bytes(b'not weights')
        self.info = dict(encoder=str(self.checkpoint), z_mean=[0.]*3, z_std=[1.]*3,
                         action_mean=[.1]*125, action_std=[2.]*125)
        self.patches = [patch('assignment.training.planning.agent.load_policy', side_effect=lambda *a: (Policy(), self.info)),
                        patch('assignment.training.training.jepa.load_model', side_effect=lambda *a: (Model(), {}))]
        for p in self.patches:
            p.start()
        self.frame = np.full((4, 8, 3), 70, np.uint8)
        self.goals = np.stack([self.frame+30, self.frame+90])

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.temp.cleanup()

    def agent(self, cls=ScoringAgent, **kw):
        a = cls(self.checkpoint, 'cpu', **kw)
        a.reset(self.goals, self.frame, 17)
        return a

    def test_alpha_refinement_constructor_and_first_decision(self):
        from .probe_refine import RefineAgent

        probe = self.root / 'probe.pt'
        torch.save(dict(mean=torch.zeros(3), std=torch.ones(3),
                        weight=torch.zeros(3, 2), bias=torch.zeros(2)), probe)
        for mode, expected_candidates in (('alpha_denoise', 130), ('alpha_grad', 130),
                                         ('alpha_grad_denoise', 132)):
            with self.subTest(mode=mode):
                planner = self.agent(RefineAgent, candidates=128, mode='alpha', clip=True,
                                     probe=str(probe), refinement=mode)
                self.assertIsNot(planner.denoise_rng, planner.generator)
                planner.policy.forward = lambda z, a, t, extra: torch.zeros_like(a)
                planner.differentiable_rollout = lambda a: a[..., :3]
                self.assertEqual(planner.step(self.frame).shape, (5, 25))
                self.assertEqual(planner.diagnostics['candidates_scored'], expected_candidates)
                self.assertEqual(planner.diagnostics['refinement_events'], 1)

    def test_exact_official_actions_and_single_rollout(self):
        baseline, test = self.agent(GoalPlanningAgent), self.agent()
        for t in range(10):
            frame = self.frame+t
            np.testing.assert_array_equal(baseline.step(frame), test.step(frame))
            torch.testing.assert_close(baseline.last_distance, test.last_distance, rtol=0, atol=0)
        self.assertEqual(test.encoder.calls, 10)
        self.assertEqual(test.diagnostics['discrepancy_n'], 9)
        # Once context fills, two executed blocks precede 16 candidate blocks.
        self.assertEqual(test.encoder.inputs[-1][1].shape, (16, 18, 125))
        test.reset(self.goals, self.frame, 17)
        fresh = self.agent()
        np.testing.assert_array_equal(test.step(self.frame), fresh.step(self.frame))
        self.assertEqual(test.diagnostics['decisions'], 1)

    def test_clipping_and_eligible_residual(self):
        a = self.agent(clip=True)
        a.step(self.frame)
        a.step(self.frame+1)
        self.assertEqual(a.diagnostics['residual_n'], 1)
        self.assertEqual(a.diagnostics['discrepancy_n'], 0)
        self.assertGreater(a.diagnostics['proposed_saturated_elements'], 0)
        _, acts = a.encoder.inputs[-1]
        self.assertLessEqual(float((acts*2+.1).abs().max()), 1.000001)

    def test_scoring_formulas(self):
        d = torch.arange(1, 17).float()[None]
        self.assertEqual(float(trajectory_cost(d)), 16)
        self.assertEqual(float(trajectory_cost(d, 'alpha')), 8.5)
        self.assertEqual(float(trajectory_cost(d, 'sustain', 2)), 8.75)
        self.assertEqual(float(trajectory_cost(d, 'sustain', 4)), 9.25)
        self.assertAlmostEqual(float(trajectory_cost(d, 'multi')), 10, places=5)
        self.assertAlmostEqual(float(trajectory_cost(d, 'multi_alpha')), 5.5, places=5)
        # Isolated single-frame dip is penalized by sustain4 relative to alpha.
        transient = torch.full((1, 16), 10.)
        transient[0, 4] = 0
        self.assertGreater(float(trajectory_cost(transient, 'sustain', 4)), float(trajectory_cost(transient, 'alpha')))

    def test_ordered_bounded_lookahead(self):
        d = torch.tensor([[10., 10., 0., 10.], [0., 10., 10., 10.], [10., 10., 10., 0.]])
        nxt = torch.tensor([[0., 10., 10., 10.], [10., 0., 10., 10.], [0., 0., 0., 0.]])
        r = lookahead_reward(d, nxt, torch.tensor(1.), torch.tensor(10.))
        torch.testing.assert_close(r, torch.tensor([0., 1., 0.]))

    def test_consensus_ignores_suffix_and_selects_supported_plan(self):
        a = torch.zeros(5, 16, 3)
        a[0, :4] = 100
        s = torch.tensor([0., 2., 2., 2., 100.])
        # Neighbor term is deterministic and invariant to unused suffix.
        v = neighbor_cost(s, a)
        a[:, 4:] = torch.randn(5, 12, 3)*1000
        torch.testing.assert_close(neighbor_cost(s, a), v)
        self.assertEqual(float(neighbor_cost(s[:1], a[:1])), 0.)
        # An isolated apparent winner has worse neighbors than a supported cluster.
        a = torch.zeros(8, 16, 3)
        a[:4, :4] = torch.arange(4).view(4, 1, 1)*.001
        a[4:, :4] = 100+torch.arange(4).view(4, 1, 1)*.001
        s = torch.tensor([0., 100., 100., 100., 2., 2., 2., 2.])
        self.assertGreaterEqual(int(neighbor_cost(s, a).argmin()), 4)

    def test_skip_deadline_natural_advance_boundary(self):
        corrected = self.agent(skip=48)
        legacy = self.agent(skip=48, legacy_skip=True)
        for a in (corrected, legacy):
            a.goals = torch.tensor([[0., 0., 0.], [10., 10., 10.], [20., 20., 20.]])
            a.gap = torch.ones(3)
            a.since = 48
        self.assertEqual(corrected.goal_index(torch.zeros(3)), 1)
        self.assertEqual(legacy.goal_index(torch.zeros(3)), 2)

    def regrasp_agent(self, **kw):
        a = self.agent(regrasp=3, patience=4, **kw)
        a.goals = torch.arange(8).float()[:, None].expand(8, 3)*10
        a.gap = torch.ones(8)
        a.index = a.furthest = 5
        return a

    def test_regrasp_steps_back_then_resumes(self):
        a, far = self.regrasp_agent(), torch.full((3,), 1000.)
        seen = [a.goal_index(far) for _ in range(12)]
        # Stall at 5 -> back 3; the earlier subgoal stalls too -> resume at 5 -> back again.
        self.assertEqual(seen, [5]*3+[2]*4+[5]*4+[2])
        self.assertEqual(a.diagnostics['regrasp_events'], 2)
        # Reaching an earlier subgoal advances normally, one at a time, and restarts the count.
        self.assertEqual(a.goal_index(a.goals[2]), 3)
        self.assertEqual((a.dwell, a.furthest), (0, 5))
        a.index = 1
        a.regrasp, a.furthest, a.dwell = 3, 1, 3
        self.assertEqual(a.goal_index(far), 0)

    def test_regrasp_skip_alternates_and_respects_last_goal(self):
        a, far = self.regrasp_agent(regrasp_skip=True), torch.full((3,), 1000.)
        seen = [a.goal_index(far) for _ in range(16)]
        self.assertEqual(seen, [5]*3+[2]*4+[5]*4+[6]*4+[3])
        self.assertEqual((a.furthest, a.diagnostics['regrasp_skips']), (6, 1))
        a.index = a.furthest = 7
        a.retries, a.dwell = 1, 3
        self.assertEqual(a.goal_index(far), 4)

    def test_regrasp_matches_control_until_first_stall(self):
        config = dict(mode='alpha', clip=True)
        control, test = self.agent(**config), self.agent(regrasp=3, patience=6, **config)
        for a in (control, test):
            a.gap = torch.zeros(2)  # never advance: guarantees a stall
            a.index = a.furthest = 1
        for t in range(5):
            np.testing.assert_array_equal(control.step(self.frame+t), test.step(self.frame+t))
        control.step(self.frame)
        test.step(self.frame)
        self.assertEqual((control.goal_trace[-1], test.goal_trace[-1]), (1, 0))
        test.reset(self.goals, self.frame, 17)
        self.assertEqual((test.goal_trace, test.dwell, test.furthest, test.retries), ([], 0, 0, 0))

    def state_agent(self, live, future=None, **kw):
        """live() and future(pred) return readouts; goals are two box cycles of three images."""
        goal = dict(count=torch.tensor([0., 0., 0., 1., 1., 1.]), holding=torch.tensor([0., 1., 1., 0., 0., 1.]),
                    box_dist_cm=torch.tensor([5., 4., 4., 40., 6., 4.]))
        def readout(z):
            if z.ndim == 3:
                return future(z)
            return goal if z.ndim == 2 else {k: torch.tensor(float(v)) for k, v in live().items()}
        with patch('experiments.nlpgpu.plan3.state_agent.load', return_value=readout):
            a = StateAgent(self.checkpoint, 'cpu', mode='alpha', clip=True, readout='x', **kw)
        a.reset(np.stack([self.frame+k for k in range(6)]), self.frame, 17)
        a.gap = torch.zeros(6)
        return a

    def test_state_picks_goal_from_grasp_and_count(self):
        now = dict(count=0, holding=0, box_dist_cm=30)
        a, z = self.state_agent(lambda: now, nudged=4), torch.zeros(3)
        self.assertEqual(a.goal_index(z), 0)          # empty and far: approach image
        now.update(box_dist_cm=5)
        self.assertEqual(a.goal_index(z), 1)          # at the box: grasp image
        now.update(holding=1)
        for _ in range(3):
            a.goal_index(z)
        self.assertEqual(a.index, 1)
        now.update(holding=0, box_dist_cm=30)         # dropped it: back to approach at once
        a.goal_index(z)
        self.assertEqual(a.goal_index(z), 0)
        now.update(count=1)                           # placed: next box, skipping the retreat image
        seen = [a.goal_index(z) for _ in range(4)]
        self.assertEqual((seen[-1], a.boxes), (4, 1))
        now.update(count=0)
        self.assertEqual([a.goal_index(z) for _ in range(3)], [4]*3)  # brief misread is ignored
        for _ in range(9):
            a.goal_index(z)
        self.assertEqual((a.boxes, a.index), (0, 0))  # a lasting drop is accepted

    def test_value_score_prefers_reaching_holding_and_keeping_stack(self):
        base = dict(count=torch.ones(4, 16), holding=torch.zeros(4, 16), box_dist_cm=torch.full((4, 16), 30.))
        base['box_dist_cm'][1, 8] = 4.                # reaches a box
        base['box_dist_cm'][2, 8], base['holding'][2, 8:] = 4., 1.  # and holds it
        base['box_dist_cm'][3, 8], base['count'][3, 8:] = 4., 0.    # reaches it but topples the stack
        a = self.state_agent(lambda: {}, lambda p: base, state='value', nudged=4)
        a.boxes, a.holding = 1, False
        s = a.adjust_score(torch.zeros(4), torch.zeros(4, 16, 3))
        self.assertEqual(s.argsort()[:2].tolist(), [2, 1])
        a.holding = True
        base['holding'][:] = 1.
        base['holding'][1, 8:] = 0.                   # drops the box
        base['holding'][2, 8:], base['count'][2, 8:] = 0., 2.  # releases it onto the stack
        s = a.adjust_score(torch.zeros(4), torch.zeros(4, 16, 3))
        self.assertEqual(int(s.argmin()), 2)
        self.assertGreater(float(s[1]), float(s[0]))

    def test_hybrid_nudges_only_when_stuck_and_only_the_wrist(self):
        now = dict(count=0, holding=0, box_dist_cm=30)
        a = self.state_agent(lambda: now, state='hybrid', stuck=3, nudged=4)
        mean, std = torch.full((125,), .1), torch.full((125,), 2.)
        x = torch.zeros(16, 16, 125)
        for expected in (False, False, True):
            a.goal_index(torch.zeros(3))
            y = a.adjust_candidates(x, mean, std)
            self.assertEqual(bool((y != x).any()), expected)
        self.assertTrue(torch.equal(y[:12], x[:12]))
        changed = (y[12:] != x[12:]).reshape(4, 16, 5, 25).any(0).any(0).any(0)
        self.assertEqual(changed.nonzero()[:, 0].tolist(), [0, 1, 2])
        self.assertLessEqual(float((y*std+mean).abs().max()), 1.000001)

    def test_guard_is_the_plain_planner_until_stuck(self):
        now = dict(count=0, holding=0, box_dist_cm=30)
        flat = lambda p: dict(count=torch.zeros(p.shape[:2]), holding=torch.zeros(p.shape[:2]),
                              box_dist_cm=30-p[..., 0])
        guard = self.state_agent(lambda: now, flat, state='guard', stuck=4, nudged=4)
        plain = self.agent(mode='alpha', clip=True)
        plain.reset(np.stack([self.frame+k for k in range(6)]), self.frame, 17)
        for a in (guard, plain):
            a.gap = torch.zeros(6)
            a.index = 2
        for t in range(3):
            np.testing.assert_array_equal(guard.step(self.frame+t), plain.step(self.frame+t))
        self.assertEqual((guard.index, guard.diagnostics['rescue_decisions']), (2, 0))
        guard.step(self.frame)
        self.assertEqual((guard.index, guard.diagnostics['rescue_decisions']), (0, 1))  # back to approach
        now.update(box_dist_cm=5)
        guard.step(self.frame)
        self.assertFalse(guard.rescuing())

    def test_all_presets_smoke(self):
        for name, config in CONFIGS.items():
            if 'state' in config or 'probe' in config:
                continue  # needs the 192-d readout; covered by the state tests
            a = self.agent(**config)
            for _ in range(2):
                b = a.step(self.frame)
                self.assertEqual(b.shape, (5, 25), name)
                self.assertTrue(np.isfinite(b).all(), name)
                self.assertLessEqual(np.abs(b).max(), 1, name)
            expected = 3 if config.get('context_risk') else 2
            self.assertEqual(a.encoder.calls, expected, name)

    def test_invalid_predictions_rejected(self):
        a = self.agent()
        with patch.object(a.encoder, 'rollout', return_value=torch.full((16, 16, 3), float('nan'))):
            with self.assertRaises(FloatingPointError):
                a.step(self.frame)

    def test_clustered_pairing_requires_all_three_seeds(self):
        base = {(s, p): dict(max_placed=1, agent_s=10) for s in (10, 20) for p in R.SEEDS}
        candidate = {(s, p): dict(max_placed=2, agent_s=20) for s, p in base}
        c = R.comparison(candidate, base)
        self.assertEqual(c['paired_scenes'], 2)
        self.assertEqual(c['ci95'], [1., 1.])
        self.assertEqual(c['ratio'], 2.)
        candidate.pop((10, 2))
        self.assertEqual(R.comparison(candidate, base)['paired_scenes'], 1)

    def test_manifest_hash_and_source_mismatch(self):
        m = dict(sources=R.source_hashes(), files={})
        m['id'] = R.identity(m)
        R.atomic(self.root/'manifest.json', m)
        self.assertEqual(R.read_manifest(self.root, verify=True), m)
        with patch.object(R, 'source_hashes', return_value={}):
            with self.assertRaisesRegex(ValueError, 'source code changed'):
                R.read_manifest(self.root, verify=True)
        m['sources'] = {}
        R.atomic(self.root/'manifest.json', m)
        with self.assertRaisesRegex(ValueError, 'content hash'):
            R.read_manifest(self.root)

    def test_retry_and_persistent_resume(self):
        m = dict(id='test', configs={'baseline': {}}, scenes=[10], seeds=[0, 2, 3], shards=1)
        calls = []
        E = SimpleNamespace(_worker={})
        def execute(E, manifest, job):
            calls.append(job)
            if len(calls) == 1:
                raise RuntimeError('transient failure')
            return dict(manifest='test', name=job[0], scene=job[1], seed=job[2], diagnostics={},
                        episode=dict(scene_seed=job[1], max_placed=1, agent_s=5.))
        with patch.object(R, 'execute', side_effect=execute):
            R.run_pending(E, m, self.root, 0, {})
            self.assertEqual(len(calls), 4)
            R.run_pending(E, m, self.root, 0, {})
            self.assertEqual(len(calls), 4)
            first = next(R.jobs(m))
            (self.root/'episodes'/(R.key(first)+'.json')).unlink()
            R.run_pending(E, m, self.root, 0, {})
            self.assertEqual(len(calls), 5)
        self.assertEqual(len(list((self.root/'failures').glob('*.json'))), 1)

    def test_permanent_failure_stays_missing(self):
        m = dict(id='test', configs={'baseline': {}}, scenes=[10], seeds=[0], shards=1)
        with patch.object(R, 'execute', side_effect=RuntimeError('permanent')):
            with self.assertRaises(RuntimeError):
                R.run_pending(SimpleNamespace(_worker={}), m, self.root, 0, {})
        self.assertFalse((self.root/'episodes').exists())
        self.assertEqual(len(list((self.root/'failures').glob('*.json'))), 3)

    def test_shards_cover_each_episode_once(self):
        m = dict(configs=CONFIGS, scenes=[10, 20], seeds=[0, 2, 3])
        all_jobs = list(R.jobs(m))
        shards = [[j for j in all_jobs if R.shard_for(j, 4) == i] for i in range(4)]
        self.assertEqual(len(set(j for shard in shards for j in shard)), len(all_jobs))


if __name__ == '__main__':
    unittest.main()
