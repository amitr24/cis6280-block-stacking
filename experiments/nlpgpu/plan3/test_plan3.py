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

    def test_all_presets_smoke(self):
        for name, config in CONFIGS.items():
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
