"""Quick look, with video: state-aware planners on recorded stalls, in scenes the readout never saw."""
import argparse
import json
from pathlib import Path

import numpy as np
from .configs import CONFIGS
from .regrasp_pilot import stalled
from .run import atomic, read_manifest, setup

ARMS = ('state_c64', 'value_c64', 'hybrid_c64')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('labels', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--shard', type=int, required=True)
    p.add_argument('--shards', type=int, default=8)
    p.add_argument('--count', type=int, default=8)
    a = p.parse_args()
    m = read_manifest(a.source)
    trained = {int(f.stem[1:]) for f in a.labels.glob('s*.npz')}
    rows = [r for r in stalled(a.source, 'alpha50_c64', None) if r['scene'] not in trained]
    rows = [rows[i] for i in sorted(np.random.default_rng(7).choice(len(rows), a.count, replace=False))]
    tasks = [(arm, r) for r in rows for arm in ARMS]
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
                          goal_trace=agent.goal_trace, state_trace=agent.state_trace,
                          diagnostics=agent.diagnostics, hardware=hardware))
        print(name, 'control', r['episode']['stage_steps'], 'now', ep['stage_steps'], ep['agent_s'], flush=True)


if __name__ == '__main__':
    main()
