"""Replay c128 stalls with evaluator-side contact logging and archived-run parity."""
import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from assignment.training.data import signals, task
from ..run import atomic, read_manifest, setup


def replay(evaluate, manifest, record):
    observations = []
    counts = []
    original_reset, original_step = task.StackTaskEnv.reset, task.StackTaskEnv.step
    goal = {}

    def capture(env):
        row = env.env.history[-1]
        observations.append({k: np.copy(v) for k, v in row.items() if k.startswith('object_')})

    def reset(env, *args, **kwargs):
        value = original_reset(env, *args, **kwargs)
        goal.update(xy=np.copy(env.goal), half=env.half)
        capture(env)
        counts.append(0)
        return value

    def step(env, action):
        result = original_step(env, action)
        capture(env)
        counts.append(int(result[-1]['placed']))
        return result

    files = manifest['files']
    with patch.object(task.StackTaskEnv, 'reset', reset), patch.object(task.StackTaskEnv, 'step', step):
        episode = evaluate.run_episode(('goal', files['policy']['path'], files['world_model']['path'],
            manifest['configs']['alpha50_c128'], record['scene'], manifest['task'], 128, None,
            files['goals']['path'], record['seed']))
    replay_agent = next(iter(evaluate._worker.values()))
    parity_fields = ('max_placed', 'stage_steps', 'final_count', 'grasp_steps', 'lifted_steps')
    parity = all(episode[k] == record['episode'][k] for k in parity_fields)
    parity &= list(replay_agent.goal_trace) == record['goal_trace']
    truth = {key: np.stack([row[key] for row in observations]) for key in observations[0]}
    events = signals.events(truth, goal['xy'], goal['half'])
    last_placement = episode['stage_steps'][-1] if episode['stage_steps'] else 0
    # Use all post-peak events. Ignore unsettled release labels at episode end.
    after = [event for event in events if event['step'] > last_placement and not event.get('unsettled')]
    for event in after:
        if event['event'] == 'drop':
            bounds = truth['object_bounds'][event['step'], event['object']]
            event['release_in_zone'] = bool(signals.in_goal_zone(bounds, goal['xy'], goal['half']))
    kinds = Counter(event['event'] for event in after)
    lifted_after = kinds['lift'] + kinds['regrasp']
    near_release = any(event.get('release_in_zone') for event in after)
    if near_release:
        furthest = 'unsuccessful release in goal zone'
    elif kinds['drop']:
        furthest = 'released outside goal zone'
    elif lifted_after:
        furthest = 'lift without recorded failed release'
    elif kinds['placement']:
        furthest = 'replacement without higher peak'
    elif kinds['grasp_attempt'] or kinds['grasp_failure']:
        furthest = 'attempt without lift'
    else:
        furthest = 'no recorded new grasp attempt'
    return dict(scene=record['scene'], seed=record['seed'], parity=bool(parity), episode=episode,
                furthest_post_peak_stage=furthest, post_peak_events=after,
                post_peak_count_trace=counts[last_placement:], post_peak_event_counts=dict(kinds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--shard', type=int, required=True)
    parser.add_argument('--shards', type=int, default=8)
    args = parser.parse_args()
    manifest = read_manifest(args.source, verify=True)
    records = [json.loads(path.read_text()) for path in sorted((args.source/'episodes').glob('alpha50_c128.*.json'))]
    if len(records) != len(manifest['scenes'])*len(manifest['seeds']):
        raise ValueError('Expected a complete source experiment')
    cases = [row for row in records if row['episode']['max_placed'] in (1, 2)]
    evaluate, hardware = setup(manifest)
    workers = list(range(args.shards))
    plan = args.out / 'replay_workers.json'
    if plan.exists():
        workers = json.loads(plan.read_text())
    if args.shard not in workers:
        return
    for record in cases[workers.index(args.shard)::len(workers)]:
        path = args.out/f"s{record['scene']}.p{record['seed']}.json"
        if path.exists():
            continue
        result = replay(evaluate, manifest, record)
        atomic(path, dict(result, hardware=hardware, manifest=manifest['id']))
        print(path.name, result['parity'], result['furthest_post_peak_stage'], flush=True)


if __name__ == '__main__':
    main()
