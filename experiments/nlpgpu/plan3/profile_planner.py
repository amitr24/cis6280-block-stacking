"""Synchronized phase microprofile on released goal images, outside evaluator timing."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from assignment.training.planning.agent import GoalPlanningAgent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    files = {k: v['path'] for k, v in manifest['files'].items()}
    torch.set_num_threads(1)
    agent = GoalPlanningAgent(files['policy'], 'cuda', world_model=files['world_model'])
    with np.load(files['goals'], allow_pickle=False) as goals:
        index = goals['seeds'].tolist().index(manifest['smoke_scene'])
        frames = goals['sub_frames'][index, :goals['sub_count'][index]]
        initial = goals['init_frames'][index]
    agent.reset(frames, initial, 0)
    phases = defaultdict(list)

    def instrument(module, method, label):
        original = getattr(module, method)
        def timed(*a, **kw):
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = original(*a, **kw)
            torch.cuda.synchronize()
            phases[label].append(time.perf_counter() - start)
            return result
        setattr(module, method, timed)

    instrument(agent, '_encode', 'encoding')
    instrument(agent.policy, 'sample', 'diffusion')
    instrument(agent.encoder.action_encoder, 'forward', 'action_encoding')
    instrument(agent.encoder, 'rollout', 'world_model_rollout')
    instrument(agent, 'step', 'total')
    for i in range(64):
        agent.step(frames[i % len(frames)])
    ms = {k: 1000*float(np.mean(v[8:])) for k, v in phases.items()}
    ms['scoring_transfers_and_bookkeeping'] = ms['total'] - sum(v for k, v in ms.items() if k != 'total')
    result = dict(manifest=manifest['id'], gpu=torch.cuda.get_device_name(),
                  measured_decisions=56, mean_ms=ms)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
