"""Replay already exposed success/failure cases with official evaluator video."""
import argparse
import json
from pathlib import Path

import numpy as np
from experiments.nlpgpu.plan3.run import atomic, read_manifest, setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pilot', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    manifest = read_manifest(args.pilot)
    records = [json.loads(p.read_text()) for p in sorted((args.pilot/'episodes').glob('baseline.*.json'))]
    if not records:
        raise ValueError('no completed baseline episodes')
    records.sort(key=lambda r: r['episode']['max_placed'])
    evaluator, hardware = setup(manifest)
    make_agent = evaluator.make_agent
    files = {k: v['path'] for k, v in manifest['files'].items()}
    for label, record in [('low_peak', records[0]), ('high_peak', records[-1])]:
        trace, previous = [], None
        evaluator._worker.clear()

        def instrument(*a):
            agent = make_agent(*a)
            step = agent.step

            def observe(frame):
                nonlocal previous
                block = step(frame)
                z = agent.frames[-1]
                lo, hi = max(0, agent.index-1), min(len(agent.goals), agent.index+2)
                distances = (agent.goals[lo:hi]-z).square().sum(-1).cpu().tolist()
                costs = agent.last_distance.cpu().tolist()
                trace.append(dict(goal=agent.index, first_goal=lo, observed_goal_distances=distances,
                                  terminal_candidate_costs=costs,
                                  action_jump=None if previous is None else float(np.linalg.norm(block[0]-previous))))
                previous = block[-1].copy()
                return block

            agent.step = observe
            return agent

        evaluator.make_agent = instrument
        args.output.mkdir(parents=True, exist_ok=True)
        job = ('goal', files['policy'], files['world_model'], manifest['configs']['baseline'],
               record['scene'], manifest['task'], 128, str(args.output/(label+'.mp4')),
               files['goals'], record['seed'])
        episode = evaluator.run_episode(job)
        atomic(args.output/(label+'.json'), dict(hardware=hardware, episode=episode, trace=trace))


if __name__ == '__main__':
    main()
