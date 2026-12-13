"""Replay recorded stalled episodes with the re-grasp planners (mechanism check, used scenes only).

Until the first stall the planner is identical to the control, so on the same scene and seed the
recorded control episode is the counterfactual. Episodes are selected BECAUSE they stalled, so the
gain here is not a benchmark estimate: it only answers whether stepping back produces new boxes.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from .configs import CONFIGS
from .run import atomic, read_manifest, setup

ARMS = ('regrasp_c64', 'regrasp_skip_c64')


def stalled(source, control, count, steps=700):
    rows = []
    for p in sorted((source/'episodes').glob(f'{control}.*.json')):
        r = json.loads(p.read_text())
        e = r['episode']
        if not e['success'] and e['steps']-(e['stage_steps'] or [0])[-1] > steps:
            rows.append(r)
    if count is None:
        return rows
    pick = np.random.default_rng(628075).choice(len(rows), count, replace=False)
    return [rows[i] for i in sorted(pick)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--shard', type=int, required=True)
    p.add_argument('--shards', type=int, default=8)
    p.add_argument('--count', type=int, default=16)
    a = p.parse_args()
    m = read_manifest(a.source)
    tasks = [(arm, r) for arm in ARMS for r in stalled(a.source, 'alpha50_c64', a.count)]
    E, hardware = setup(m)
    (a.out/'video').mkdir(parents=True, exist_ok=True)
    f = m['files']
    for arm, r in tasks[a.shard::a.shards]:
        name = f'{arm}.s{r["scene"]}.p{r["seed"]}'
        path = a.out/'episodes'/(name+'.json')
        if path.exists():
            continue
        ep = E.run_episode(('goal', f['policy']['path'], f['world_model']['path'], CONFIGS[arm], r['scene'],
                            m['task'], 128, str(a.out/'video'/(name+'.mp4')), f['goals']['path'], r['seed']))
        agent = next(iter(E._worker.values()))
        atomic(path, dict(name=arm, scene=r['scene'], seed=r['seed'], episode=ep, control=r['episode'],
                          goal_trace=agent.goal_trace, diagnostics=agent.diagnostics, hardware=hardware))
        print(name, 'control', r['episode']['stage_steps'], 'now', ep['stage_steps'], flush=True)


if __name__ == '__main__':
    main()
