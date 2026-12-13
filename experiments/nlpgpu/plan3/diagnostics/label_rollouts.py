"""Offline diagnostic: record each decision's latent next to TRUE simulator state, on used scenes.

Labels are for testing what the frozen latent encodes. Nothing here feeds a submitted planner.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from experiments.nlpgpu.plan3.configs import CONFIGS
from experiments.nlpgpu.plan3.run import read_manifest, setup

FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')


def labels(env):
    from assignment.training.data.signals import row_hand_parts, row_lifted, structure, tower
    sim, row = env.env, env.env.history[-1]
    m, d = sim.model, sim.data
    names = [m.body(i).name for i in range(m.nbody)]
    tips = np.stack([d.xpos[names.index(f'right_{f}_DP')] for f in FINGERS])
    hand = tips[[0, 2]].mean(0)
    parts, thumb = row_hand_parts(row)
    members, _ = tower(row, env.goal, env.half)
    _, height = structure(row, env.goal, env.half)
    free = ~members & (row['object_ground_contacts'] == 0)
    lifted = row_lifted(row) & ~members
    near = np.linalg.norm(row['object_pose'][:, :3]-hand, axis=1)
    return dict(holding=float((lifted & (parts >= 2)).any()), touching=float((parts >= 2).any()),
                count=float(members.sum()), height_cm=100*float(height),
                held_height_cm=100*float(row['object_bounds'][lifted, 0, 2].max()) if lifted.any() else 0.,
                box_dist_cm=100*float(near[free].min()) if free.any() else np.nan,
                hand_x_cm=100*float(hand[0]), hand_y_cm=100*float(hand[1]), hand_z_cm=100*float(hand[2]),
                **{f'thumb_{f}_cm': 100*float(np.linalg.norm(tips[0]-tips[i])) for i, f in enumerate(FINGERS) if i})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--shard', type=int, required=True)
    p.add_argument('--shards', type=int, default=8)
    p.add_argument('--count', type=int, default=48)
    a = p.parse_args()
    m = read_manifest(a.source)
    E, _ = setup(m)
    from assignment.training.data import task as T
    live, reset, make = [None], T.StackTaskEnv.reset, E.make_agent

    def tracked_reset(self, *x, **k):
        live[0] = self
        return reset(self, *x, **k)
    T.StackTaskEnv.reset = tracked_reset
    a.out.mkdir(parents=True, exist_ok=True)
    f = m['files']
    for i, scene in enumerate(m['scenes'][:a.count]):
        path, seed = a.out/f's{scene}.npz', m['seeds'][i % 3]
        if i % a.shards != a.shard or path.exists():
            continue
        zs, rows, pred = [], [], []

        def instrument(*x):
            agent = make(*x)
            if not hasattr(agent, 'plain_step'):
                agent.plain_step = agent.step
            def step(frame):
                rows.append(labels(live[0]))
                block = agent.plain_step(frame)
                zs.append(agent.frames[-1].cpu().numpy())
                pred.append(agent.pending[0].cpu().numpy())
                return block
            agent.step = step
            return agent
        E.make_agent = instrument
        ep = E.run_episode(('goal', f['policy']['path'], f['world_model']['path'], CONFIGS['regrasp_skip_c64' if i % 2 else 'alpha50_c64'],
                            scene, m['task'], 128, None, f['goals']['path'], seed))
        keys = list(rows[0])
        np.savez(path, z=np.stack(zs), pred=np.stack(pred), y=np.array([[r[k] for k in keys] for r in rows]),
                 keys=keys, scene=scene, seed=seed, episode=json.dumps(ep))
        print(scene, seed, ep['max_placed'], len(zs), 'holding', np.mean([r['holding'] for r in rows]).round(3), flush=True)


if __name__ == '__main__':
    main()
