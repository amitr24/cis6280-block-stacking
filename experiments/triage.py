"""Failure triage for the four-box stacking task.

Runs an agent on val scenes, records the privileged simulator state at every control
step, labels events with the repo's own labeler (assignment.training.data.signals.events:
grasp_attempt, lift, grasp_failure, placement, drop, collapse, ground_fall, regrasp),
and classifies why each episode stopped making progress.

Agents:
  df       visual student policy, no planning (needs --policy, --world-model, a GPU)
  goal     visual student + 16-candidate subgoal planner (also needs --goals)
  teacher  privileged BC teacher that collected the dataset (needs --teacher)
  scripted privileged scripted controller with recovery (the subgoal source; no checkpoint)

Run:        python triage.py run --agent df --policy P --world-model W --scenes 50 --out df.json
Summarize:  python triage.py summary teacher.json df.json goal.json
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

HORIZON = 1795
STRIDE = 5
FAILURES = ('grasp_failure', 'drop', 'collapse', 'ground_fall')


def init_worker(counter, gpus):
    with counter.get_lock():
        rank = counter.value
        counter.value += 1
    gpu = gpus[rank % len(gpus)]
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = str(gpu)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    import torch
    torch.set_num_threads(1)


def nominal_order(scene):
    """The scripted controller's box order for this scene (short first, heavier first within a height)."""
    from cube_pick.varied_boxes import VariedBoxController, VariedBoxEnv
    env = VariedBoxEnv(seed=scene, resolution=64)
    try:
        return [int(i) for i in VariedBoxController(env, 'nominal', scene).order]
    finally:
        env.close()


def placement_offsets(truth, step, obj, goal_xy):
    """XY offset (mm) of a placed object from the centre of what it rests on (or the goal centre)."""
    t = min(step + 20, len(truth['object_pose']) - 1)
    pose = truth['object_pose'][t]
    parents = np.flatnonzero(truth['object_support'][t][:, obj])
    ref = pose[parents[0], :2] if len(parents) else np.asarray(goal_xy)
    return float(np.linalg.norm(pose[obj, :2] - ref) * 1000), int(parents[0]) if len(parents) else -1


def classify(ev, placed_curve, max_placed, final_placed, steps):
    """Why the episode stopped short of 4: one label, judged after the last progress."""
    if max_placed >= 4:
        return 'success'
    peak = int(np.argmax(placed_curve)) if len(placed_curve) else 0
    after = [e for e in ev if e['step'] > peak]
    kinds = Counter(e['event'] for e in after)
    if final_placed < max_placed and kinds['collapse']:
        return 'tower_collapsed'
    if kinds['grasp_failure'] >= 3:
        return 'grasp_failure_loop'
    if kinds['drop'] + kinds['ground_fall'] >= 2:
        return 'drop_loop'
    if kinds['drop']:
        return 'misplaced_or_dropped'
    last_attempt = max([e['step'] for e in after if e['event'] == 'grasp_attempt'], default=peak)
    if steps - last_attempt > 300:
        return 'stalled_no_attempt'
    if kinds['lift'] + kinds['regrasp']:
        return 'timeout_while_carrying'
    return 'other'


def episode(job):
    kind, policy, world_model, goals, teacher, scene, sample_seed = job
    from assignment.training.data.signals import events, tower
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    t0 = time.time()
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=HORIZON, terminate_on_ground=False), scene)
    env.reset(('init', scene))
    env.env.resolution = 128
    sim = env.env
    goal_xy, half = (sim.config.goal_x, sim.config.goal_y), sim.config.goal_half_width
    act, block, subgoal = None, None, []
    if kind in ('df', 'goal'):
        from assignment.training.planning.evaluate import make_agent, scene_goal_frames
        config = dict(candidates=16, generate=16, execute=1, tau=.25) if kind == 'goal' else dict(generate=16, execute=1)
        agent = make_agent(kind, policy, world_model, config)
        if kind == 'goal':
            agent.reset(*scene_goal_frames(goals, scene), scene + 1_000_000 * sample_seed)
        else:
            agent.reset(scene + 1_000_000 * sample_seed)
    elif kind == 'teacher':
        from assignment.training.data.teacher import BCPolicy
        agent = BCPolicy(sim, dict(checkpoint=teacher, execute=5))
    elif kind == 'scripted':
        from assignment.training.data.scripted import ScriptedStackPolicy
        agent = ScriptedStackPolicy(sim, 'nominal', scene, recovery=True)
    else:
        raise ValueError(kind)
    rows = [sim.history[-1]]
    placed_curve = []
    info = {}
    step = 0
    for step in range(HORIZON):
        if kind in ('df', 'goal'):
            if step % STRIDE == 0:
                block = agent.step(np.concatenate(list(sim.render()), axis=1))
                if kind == 'goal':
                    subgoal.append(int(agent.index))
            action = block[step % STRIDE]
        else:
            action, _ = agent.action(sim, sim.elapsed_steps)
            if action is None:
                break
        _, _, terminated, truncated, info = env.step(action)
        rows.append(sim.history[-1])
        placed_curve.append(int(info['placed']))
        if terminated or truncated:
            break
    env.close()
    truth = {k: np.stack([r[k] for r in rows]) for k in rows[0] if k.startswith('object_')}
    ev = events(truth, goal_xy, half)
    order = nominal_order(scene)
    max_placed = max(placed_curve, default=0)
    final_placed = placed_curve[-1] if placed_curve else 0
    placements = []
    for e in ev:
        if e['event'] == 'placement':
            off, parent = placement_offsets(truth, e['step'], e['object'], goal_xy)
            placements.append(dict(step=e['step'], object=e['object'], offset_mm=round(off, 1), on=parent))
    # Time (control steps) at which the tower first reached k boxes.
    reach = [next((t + 1 for t, c in enumerate(placed_curve) if c >= k), None) for k in range(1, 5)]
    first_grasp = [e['object'] for e in ev if e['event'] == 'grasp_attempt']
    return dict(scene=scene, agent=kind, sample_seed=sample_seed, steps=step + 1, max_placed=int(max_placed),
                final_placed=int(final_placed), reach_steps=reach, label=classify(ev, placed_curve, max_placed,
                                                                                    final_placed, step + 1),
                events=ev, event_counts=dict(Counter(e['event'] for e in ev)), placements=placements,
                nominal_order=order, grasp_sequence=first_grasp, subgoal_final=subgoal[-1] if subgoal else None,
                seconds=round(time.time() - t0, 1))


def run(args):
    from assignment.training.data.signals import scene_split
    seeds, s = [], args.start_seed
    while len(seeds) < args.scenes:
        if scene_split(s) == 'val':
            seeds.append(s)
        s += 1
    jobs = [(args.agent, args.policy, args.world_model, args.goals, args.teacher, sc, args.seed) for sc in seeds]
    ctx = mp.get_context('spawn')
    gpus = [int(g) for g in args.gpus.split(',')]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init_worker,
                             initargs=(ctx.Value('i', 0), gpus)) as pool:
        results = list(pool.map(episode, jobs))
    meta = dict(agent=args.agent, policy=args.policy, world_model=args.world_model, teacher=args.teacher,
                scenes=len(seeds), start_seed=args.start_seed, sample_seed=args.seed, wall_s=round(time.time() - t0))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(dict(meta=meta, episodes=results), default=int))
    print(json.dumps(meta), flush=True)
    summary([args.out])


def summarize_one(eps):
    n = len(eps)
    out = dict(episodes=n, mean_boxes=round(float(np.mean([e['max_placed'] for e in eps])), 2),
               reached={f'>={k}': round(sum(e['max_placed'] >= k for e in eps) / n, 2) for k in range(1, 5)},
               collapsed_from_peak=round(sum(e['final_placed'] < e['max_placed'] for e in eps) / n, 2))
    out['why_it_stopped'] = dict(Counter(e['label'] for e in eps).most_common())
    # Per stage k: of the episodes that reached k-1 boxes, how many reached k, how long it took,
    # and what went wrong on the way.
    stages = {}
    for k in range(1, 5):
        tried = [e for e in eps if e['max_placed'] >= k - 1]
        got = [e for e in tried if e['max_placed'] >= k]
        dur = [e['reach_steps'][k - 1] - (e['reach_steps'][k - 2] if k > 1 else 0) for e in got
               if e['reach_steps'][k - 1] is not None and (k == 1 or e['reach_steps'][k - 2] is not None)]
        fails = Counter()
        for e in tried:
            lo = e['reach_steps'][k - 2] if k > 1 and e['reach_steps'][k - 2] else 0
            hi = e['reach_steps'][k - 1] or e['steps']
            fails.update(x['event'] for x in e['events'] if lo <= x['step'] < hi and x['event'] in FAILURES)
        stages[str(k)] = dict(started=len(tried), succeeded=len(got),
                              rate=round(len(got) / len(tried), 2) if tried else None,
                              median_steps=int(np.median(dur)) if dur else None,
                              failure_events_per_episode={f: round(fails[f] / len(tried), 2) for f in FAILURES}
                              if tried else None)
    out['per_box'] = stages
    offs = [p['offset_mm'] for e in eps for p in e['placements'] if p['on'] >= 0]
    base = [p['offset_mm'] for e in eps for p in e['placements'] if p['on'] < 0]
    out['stack_offset_mm'] = dict(n=len(offs), median=round(float(np.median(offs)), 1) if offs else None,
                                  p90=round(float(np.percentile(offs, 90)), 1) if offs else None)
    out['base_offset_from_goal_mm'] = dict(n=len(base), median=round(float(np.median(base)), 1) if base else None)
    # Does it pick the box the scripted plan (and the teacher it was distilled from) would pick next?
    first = [e for e in eps if e['grasp_sequence']]
    out['first_grasp_matches_plan'] = round(sum(e['grasp_sequence'][0] == e['nominal_order'][0]
                                                for e in first) / len(first), 2) if first else None
    out['sec_per_episode'] = round(float(np.mean([e['seconds'] for e in eps])), 1)
    return out


def summary(paths):
    for path in paths:
        data = json.loads(Path(path).read_text())
        print(f"\n=== {Path(path).name}  agent={data['meta']['agent']}  policy={data['meta'].get('policy')}")
        print(json.dumps(summarize_one(data['episodes']), indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--agent', choices=('df', 'goal', 'teacher', 'scripted'), required=True)
    r.add_argument('--policy')
    r.add_argument('--world-model')
    r.add_argument('--goals')
    r.add_argument('--teacher')
    r.add_argument('--scenes', type=int, default=50)
    r.add_argument('--start-seed', type=int, default=100000)
    r.add_argument('--seed', type=int, default=0)
    r.add_argument('--workers', type=int, default=8)
    r.add_argument('--gpus', default='0')
    r.add_argument('--out', required=True)
    s = sub.add_parser('summary')
    s.add_argument('paths', nargs='+')
    args = p.parse_args()
    run(args) if args.cmd == 'run' else summary(args.paths)


if __name__ == '__main__':
    main()
