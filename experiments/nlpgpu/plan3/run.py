"""Immutable manifests, explicit stages, per-episode resume, fixed-shard GPU workers.

Run as python -m experiments.nlpgpu.plan3.run --help from repository root.
No goals generation, scheduler assumptions, or modification of the official evaluator.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

import numpy as np
from .configs import CONFIGS, SCREEN, CONTROLS

ROOT = Path(__file__).resolve().parents[3]
TASK = dict(target_count=4, horizon=1795, terminate_on_ground=False)
SEEDS = (0, 2, 3)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def source_hashes():
    paths = (list((ROOT/'assignment').rglob('*.py'))+list(Path(__file__).parent.glob('*.py'))
             +list(Path(__file__).parent.glob('*.sbatch'))+list(Path(__file__).parent.glob('linear_probe.pt'))+list(Path(__file__).parent.glob('release_probe.pt'))+[ROOT/'experiments/nlpgpu/gpu_probe.py'])
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def integers(path):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, list) or any(type(v) is not int for v in data) or len(data) != len(set(data)):
        raise ValueError(f'{path}: expected a JSON list of unique integer scene seeds')
    return data


def initialize(a):
    scenes = integers(a.scenes)
    required = dict(screen=20, confirm=50, scaling=50, recovery=8, recovery_budget=8, research=12, selection_tuning=6, refinement=6, alpha_refinement=8, overnight=300, reachable=75, stall_fixes=75, regrasp=12, state_dev=27, state_test=12, benchmark_sample=75, final=300)[a.phase]
    scene_counts = (6, 12, 75) if a.phase == 'refinement' else (required,)
    if a.phase in ('stall_fixes', 'alpha_refinement'):
        scene_counts = (8, 75)
    if len(scenes) not in scene_counts:
        raise ValueError(f'{a.phase} requires a scene count in {scene_counts}')
    from assignment.training.data.signals import scene_split
    if any(scene_split(s) != 'val' for s in scenes):
        raise ValueError('all scenes must belong to val split')
    with np.load(a.goals, allow_pickle=False) as g:
        available = set(g['seeds'].tolist())
        if not set(scenes) <= available:
            raise ValueError('scenes missing from frozen goals; generation is not authorized')
        if not {'sub_frames', 'sub_count', 'init_frames'} <= set(g.files):
            raise ValueError('frozen goals must contain dense supplied subgoals')
        rows = {int(s): i for i, s in enumerate(g['seeds'])}
        if any(int(g['sub_count'][rows[s]]) < 1 for s in scenes):
            raise ValueError('empty scene goals')
    exclusions = integers(a.used_scenes) if a.used_scenes else []
    if a.phase in ('screen', 'confirm', 'recovery', 'research', 'regrasp', 'state_test', 'benchmark_sample'):
        if a.used_scenes is None:
            raise ValueError('fresh stages require --used-scenes complete prior exposure inventory')
        if set(scenes) & set(exclusions):
            raise ValueError('fresh stage overlaps prior exposure inventory')
    if a.phase in ('final', 'overnight'):
        official, seed = [], 100000
        while len(official) < 300:
            if scene_split(seed) == 'val':
                official.append(seed)
            seed += 1
        if set(scenes) != set(official):
            raise ValueError('final must use the exact official 300 validation scenes')
    parent = read_manifest(a.parent_out, verify=a.phase != 'recovery_budget') if a.parent_out else None
    if a.phase in ('confirm', 'scaling', 'recovery_budget', 'final') and parent is None:
        raise ValueError('this stage requires --parent-out for exposure and selection audit')
    if a.phase == 'recovery_budget' and (parent['phase'] != 'recovery' or scenes != parent['scenes']):
        raise ValueError('recovery budget ablation requires the exact paired recovery pilot scenes')
    if a.phase == 'confirm':
        if parent['phase'] != 'screen' or set(scenes) & set(parent['scenes']):
            raise ValueError('confirmation must follow screen and use disjoint scenes')
        promoted = json.loads((a.parent_out/'promoted.json').read_text())
        if promoted['manifest'] != parent['id'] or set(a.configs or []) != set(promoted['configs']):
            raise ValueError('confirm configs must equal preregistered complete-screen promotion')
        if not set(parent['scenes']) <= set(exclusions):
            raise ValueError('add all screen scenes to confirmation exposure inventory')
    if a.phase == 'scaling' and (parent['phase'] != 'confirm' or set(scenes) != set(parent['scenes'])):
        raise ValueError('scaling uses the same 50 scenes as confirmation; descriptive compute curve')
    names = a.configs or list(SCREEN)
    catalog = CONFIGS | (parent['configs'] if parent else {})
    final_candidates = set(parent['configs']) if parent else set()
    if parent and parent['phase'] == 'recovery_budget':
        final_candidates.update(('baseline', 'alpha50_legacy', 'alpha50_recovery'))
    if a.phase == 'final' and (parent['phase'] not in ('confirm', 'scaling', 'recovery', 'recovery_budget') or not set(names) <= final_candidates):
        raise ValueError('final methods must come from the completed parent or its recovery pilot')
    if a.phase == 'scaling' and not set(names) <= set(parent['configs']):
        raise ValueError('scaling methods must have been evaluated in confirmation')
    if len(set(names)) != len(names):
        raise ValueError('duplicate config names')
    configs = {n: catalog[n] for n in names}
    recovery_lineage = a.phase in ('recovery', 'research') or (parent and parent['phase'] in ('recovery', 'recovery_budget'))
    controls = ('baseline', 'alpha50_legacy') if recovery_lineage else CONTROLS
    if a.phase in ('regrasp', 'state_test', 'selection_tuning', 'refinement'):
        controls = ('baseline', 'alpha50_c64')
    if a.phase in ('reachable', 'stall_fixes', 'alpha_refinement'):
        controls = ('baseline', 'alpha50_c128')
    if a.phase == 'overnight':
        if len(names) != 2:
            raise ValueError('overnight validation uses baseline and one selected planner')
        controls = ('baseline',)
    if a.phase == 'state_dev':
        controls = ()  # reuses the recorded controls from the 75-scene sample
    if a.phase == 'recovery_budget':
        if names not in (['alpha50_recovery48'], ['alpha50_c64', 'alpha50_context']):
            raise ValueError('evaluate a predeclared paired budget ablation')
    elif a.phase == 'benchmark_sample':
        if 'baseline' not in names or len(names) > 2:
            raise ValueError('benchmark sample requires the baseline and at most one finalist')
    elif not set(controls) <= set(names):
        raise ValueError(f'retain controls: {controls}')
    if a.phase == 'scaling':
        if a.scale_method is None or a.scale_method not in names:
            raise ValueError('scaling requires one --scale-method from the confirmed --configs')
        if set(names) != set(CONTROLS) | {a.scale_method}:
            raise ValueError('scale exactly one selected objective, retaining fixed controls')
        configs = {n: CONFIGS[n] for n in CONTROLS}
        for k in (16, 32, 64):
            n = a.scale_method if k == 16 else f'{a.scale_method}_c{k}'
            configs[n] = dict(CONFIGS[a.scale_method], candidates=k)
    files = {k: dict(path=str(Path(v).resolve()), sha256=digest(v))
             for k, v in dict(policy=a.policy, world_model=a.world_model, goals=a.goals).items()}
    if parent and (files != parent['files'] or a.gpu_name != parent['gpu'] or a.shards != parent['shards']):
        raise ValueError('parent stages must use identical artifacts, GPU model and worker layout')
    manifest = dict(schema=1, phase=a.phase, scenes=scenes, excluded_scenes=exclusions,
                    smoke_scene=min(set(exclusions) & available) if set(exclusions) & available else scenes[0],
                    seeds=SEEDS, configs=configs, task=TASK, shards=a.shards,
                    files=files, sources=source_hashes(), gpu=a.gpu_name, parent=parent and parent['id'],
                    promotion=dict(max_methods=3, max_compute_ratio=3., ranking='paired mean vs baseline'))
    manifest['id'] = identity(manifest)
    out = a.out/'manifest.json'
    if out.exists():
        if json.loads(out.read_text()) != json.loads(json.dumps(manifest)):
            raise ValueError('immutable manifest differs; use a NEW output directory')
    else:
        atomic(out, manifest)
    print(f'manifest {manifest["id"]}: {len(configs)*len(scenes)*3} episodes', flush=True)


def read_manifest(out, verify=False):
    m = json.loads((out/'manifest.json').read_text())
    check = dict(m)
    check.pop('id')
    if identity(check) != m['id']:
        raise ValueError('manifest content hash mismatch')
    if verify:
        if source_hashes() != m['sources']:
            raise ValueError('source code changed since manifest creation')
        for f in m['files'].values():
            if digest(f['path']) != f['sha256']:
                raise ValueError(f'frozen artifact changed: {f["path"]}')
    return m


def jobs(m):
    # Interleave configurations using a deterministic scene/seed-specific order.
    for scene in m['scenes']:
        for seed in m['seeds']:
            names = sorted(m['configs'], key=lambda n: identity([scene, seed, n]))
            for name in names:
                yield name, scene, seed


def key(job):
    n, s, p = job
    return f'{n}.s{s}.p{p}'


def shard_for(job, shards):
    return int(identity(job), 16) % shards


def setup(m):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    from assignment.training.planning import evaluate as E
    from assignment.training.planning.agent import GoalPlanningAgent
    from .agent import ScoringAgent
    from .state_agent import StateAgent
    from .linear_probe import ProbeAgent
    from .probe_refine import RefineAgent
    from .stall_fix import StallFixAgent
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    gpu = torch.cuda.get_device_name(0)
    if gpu != m['gpu']:
        raise ValueError(f'GPU mismatch: {gpu} vs {m["gpu"]}')
    def make_agent(kind, checkpoint, world_model, config):
        k = identity([checkpoint, world_model, config])
        if k not in E._worker:
            E._worker.clear()
            agent_cls = (GoalPlanningAgent if config == CONFIGS['baseline'] else
                         RefineAgent if 'refinement' in config else
                         StallFixAgent if 'stall_fix' in config else
                         ProbeAgent if 'probe' in config else
                         StateAgent if 'state' in config else ScoringAgent)
            E._worker[k] = agent_cls(checkpoint, 'cuda', world_model=world_model, **config)
        return E._worker[k]
    E.make_agent = make_agent
    return E, dict(gpu=gpu, torch=torch.__version__, cuda=torch.version.cuda,
                   python=platform.python_version(), visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
                   egl=os.environ.get('MUJOCO_EGL_DEVICE_ID'), worker=os.environ.get('SLURM_JOB_ID'),
                   driver=subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).strip().splitlines()[0],
                   devices=subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,driver_version', '--format=csv,noheader'], text=True).strip())


def execute(E, m, job, smoke=False):
    name, scene, seed = job
    f = m['files']
    task = dict(m['task'], horizon=400) if smoke else m['task']
    ep = E.run_episode(('goal', f['policy']['path'], f['world_model']['path'], m['configs'][name],
                        scene, task, 128, None, f['goals']['path'], seed))
    agent = next(iter(E._worker.values()))
    return dict(manifest=m['id'], name=name, scene=scene, seed=seed, episode=ep,
                diagnostics=getattr(agent, 'diagnostics', {}), skips=getattr(agent, 'stalls', 0),
                goal_trace=list(getattr(agent, 'goal_trace', [])),
                state_trace=list(getattr(agent, 'state_trace', [])))


def valid_record(path, m, job):
    if not path.exists():
        return False
    r = json.loads(path.read_text())
    if r['manifest'] != m['id'] or (r['name'], r['scene'], r['seed']) != job:
        raise ValueError(f'episode identity mismatch: {path}')
    ep = r['episode']
    if ep['scene_seed'] != job[1] or not 0 <= ep['max_placed'] <= 4 or not np.isfinite(ep['agent_s']) or ep['agent_s'] <= 0:
        raise ValueError(f'invalid episode record: {path}')
    return True


def work(a):
    # flock releases automatically on crash/requeue; no expiring lease or stale claim takeover.
    import fcntl
    m = read_manifest(a.out, verify=True)
    if not 0 <= a.shard < m['shards']:
        raise ValueError('invalid shard')
    lock = (a.out/f'worker-{a.shard}.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    E, hardware = setup(m)
    run_pending(E, m, a.out, a.shard, hardware)


def run_pending(E, m, out, shard, hardware):
    """Separately testable persistent execution loop; failures never count as completed work."""
    if m.get('phase') in ('research', 'refinement', 'alpha_refinement', 'overnight', 'reachable', 'stall_fixes', 'selection_tuning', 'regrasp', 'state_dev', 'state_test', 'benchmark_sample'):
        import fcntl
        from contextlib import ExitStack
        (out/'claims').mkdir(exist_ok=True)
        ordered = list(jobs(m))
        ordered = ordered[shard:] + ordered[:shard]
        for job in ordered:
            with ExitStack() as stack:
                lock = stack.enter_context((out/'claims'/key(job)).open('a'))
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                run_job(E, m, out, job, hardware)
        return
    for job in jobs(m):
        if shard_for(job, m['shards']) == shard:
            run_job(E, m, out, job, hardware)


def run_job(E, m, out, job, hardware):
    path = out/'episodes'/(key(job)+'.json')
    if valid_record(path, m, job):
        return
    for attempt in range(1, 4):
        try:
            r = execute(E, m, job)
            r.update(hardware=hardware)
            atomic(path, r)
            valid_record(path, m, job)
            print(key(job), r['episode']['max_placed'], r['episode']['agent_s'], flush=True)
            break
        except Exception:
            atomic(out/'failures'/(key(job)+f'.{time.time_ns()}.attempt{attempt}.json'),
                   dict(manifest=m['id'], attempt=attempt, traceback=traceback.format_exc(), hardware=hardware))
            E._worker.clear()
            if attempt == 3:
                raise  # block stage completion; rerun resumes missing episodes


def smoke(a):
    m = read_manifest(a.out, verify=True)
    E, hardware = setup(m)
    from .gpu_parity import check
    atomic(a.out/'gpu_parity.json', check(m))
    for name in m['configs']:
        # Full baseline/alpha episodes verify task end and metric path; others are compatibility pilots.
        short = m['phase'] in ('refinement', 'alpha_refinement', 'reachable', 'stall_fixes') or name not in ('baseline', 'alpha50')
        r = execute(E, m, (name, m['smoke_scene'], 0), smoke=short)
        atomic(a.out/'smoke'/(name+'.json'), dict(r, hardware=hardware))
        print('smoke', name, r['episode']['agent_s'], flush=True)
    if m['phase'] in ('refinement', 'alpha_refinement', 'reachable', 'stall_fixes'):
        rows = {n: json.loads((a.out/'smoke'/(n+'.json')).read_text()) for n in m['configs']}
        baseline = rows['baseline']['episode']['agent_s']
        ratios = {n: r['episode']['agent_s']/baseline for n,r in rows.items()}
        atomic(a.out/'compute_gate.json', dict(ratios=ratios, limit=2.7, pilot_steps=400))
        if max(ratios.values()) > 2.7:
            raise RuntimeError('refinement smoke exceeded 2.7x safety gate; workers blocked')



def comparison(data, control):
    """Complete triplets only; bootstrap entire scenes with the fixed seed average inside."""
    scenes = sorted({s for s, _ in data} & {s for s, _ in control})
    scenes = [s for s in scenes if all((s, p) in data and (s, p) in control for p in SEEDS)]
    if not scenes:
        return dict(paired_scenes=0)
    delta = np.array([np.mean([data[s, p]['max_placed']-control[s, p]['max_placed'] for p in SEEDS]) for s in scenes])
    rng = np.random.default_rng(20261212)
    boot = rng.choice(delta, (10000, len(delta)), replace=True).mean(1)
    t = np.mean([data[s, p]['agent_s'] for s in scenes for p in SEEDS])
    b = np.mean([control[s, p]['agent_s'] for s in scenes for p in SEEDS])
    return dict(paired_scenes=len(scenes), delta=float(delta.mean()),
                ci95=[float(v) for v in np.quantile(boot, [.025, .975])],
                agent_s=float(t), baseline_agent_s=float(b), ratio=float(t/b))


def summarize(m, rows):
    out = []
    for name, d in rows.items():
        episodes = list(d.values())
        v = np.array([e['max_placed'] for e in episodes])
        ge = [float(np.mean(v >= k)) if len(v) else None for k in range(1, 5)]
        conditional = [float(np.sum(v >= k+1)/np.sum(v >= k)) if np.sum(v >= k) else None for k in range(1, 4)]
        out.append(dict(name=name, n=len(v), expected=len(m['scenes'])*3,
                        mean=float(v.mean()) if len(v) else None,
                        hist={str(k): int(np.sum(v == k)) for k in range(5)}, reached=ge,
                        conditional_progression=conditional,
                        failures=dict(no_stack=int(np.sum(v == 0)),
                                      no_grasp=sum(e['grasp_steps'] == 0 for e in episodes),
                                      ground_fall=sum(e['ground_falls'] > 0 for e in episodes),
                                      final_below_peak=sum(e['final_count'] < e['max_placed'] for e in episodes)),
                        comparisons={c: comparison(d, rows.get(c, rows.get(c+'_c16', {}))) for c in CONTROLS+('alpha50_c64',)+(('alpha50_c128',) if 'alpha50_c128' in rows else ())}))
    return out


def report(a):
    m = read_manifest(a.out)
    rows = {name: {} for name in m['configs']}
    diagnostics = {name: {} for name in m['configs']}
    software = set()
    for job in jobs(m):
        path = a.out/'episodes'/(key(job)+'.json')
        if valid_record(path, m, job):
            r = json.loads(path.read_text())
            if r['hardware']['gpu'] != m['gpu']:
                raise ValueError('mixed GPU model in results')
            software.add(tuple(r['hardware'][k] for k in ('torch', 'cuda', 'python', 'driver')))
            if len(software) > 1:
                raise ValueError('mixed Torch/CUDA/Python/driver software stacks in results')
            rows[job[0]][job[1:]] = r['episode']
            for k, v in r['diagnostics'].items():
                diagnostics[job[0]][k] = diagnostics[job[0]].get(k, 0)+v
    summary = summarize(m, rows)
    atomic(a.out/'summary.json', dict(manifest=m['id'], exploratory=True, results=summary, diagnostics=diagnostics,
                                     failed_attempts=len(list((a.out/'failures').glob('*.json')))))
    with (a.out/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['name', 'n', 'expected', 'mean', 'paired_scenes', 'delta', 'lo', 'hi', 'agent_s', 'baseline_agent_s', 'ratio'])
        writer.writeheader()
        for r in summary:
            c = dict(r['comparisons']['baseline'])
            ci = c.pop('ci95', [None, None])
            writer.writerow(dict({k: r[k] for k in ('name', 'n', 'expected', 'mean')}, **c, lo=ci[0], hi=ci[1]))
    print(json.dumps(summary, indent=2))
    if m['phase'] == 'overnight' and all(row['n'] == row['expected'] for row in summary):
        from assignment.training.planning import evaluate as official
        for name, episodes in rows.items():
            for seed in SEEDS:
                records = [episodes[scene, seed] for scene in m['scenes']]
                metrics = official.summarize(records, m['task']['target_count'])
                metrics['mean_max_placed'] = float(np.mean([r['max_placed'] for r in records]))
                atomic(a.out/'ta_eval'/f'{name}.seed{seed}.json', dict(
                    sample_seed=seed, config=m['configs'][name], split='val', task=m['task'],
                    summary=metrics, episodes=records, manifest=m['id']))
    if a.command == 'promote':
        if m['phase'] != 'screen' or any(r['n'] != r['expected'] for r in summary):
            raise ValueError('promotion requires a COMPLETE screen, with no failed/missing pairs')
        eligible = [r for r in summary if r['name'] not in CONTROLS and
                    r['comparisons']['baseline']['ratio'] <= 3 and r['comparisons']['baseline']['delta'] > 0]
        eligible.sort(key=lambda r: (-r['comparisons']['baseline']['delta'],
                                     r['comparisons']['baseline']['ratio'], r['name']))
        selected = list(CONTROLS)+[r['name'] for r in eligible[:3]]
        atomic(a.out/'promoted.json', dict(manifest=m['id'], configs=selected,
                                          rule=m['promotion'], inference='exploratory, not multiplicity-adjusted'))
        print('PROMOTED', ' '.join(selected))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    init = sub.add_parser('init')
    init.add_argument('--phase', choices=('screen', 'confirm', 'scaling', 'recovery', 'recovery_budget', 'research', 'refinement', 'alpha_refinement', 'overnight', 'reachable', 'stall_fixes', 'selection_tuning', 'regrasp', 'state_dev', 'state_test', 'benchmark_sample', 'final'), required=True)
    for arg in ('policy', 'world-model', 'goals', 'scenes'):
        init.add_argument('--'+arg, type=Path, required=True)
    init.add_argument('--used-scenes', type=Path)
    init.add_argument('--parent-out', type=Path)
    init.add_argument('--scale-method', choices=CONFIGS)
    init.add_argument('--configs', nargs='+', help='preset names, or exact final method names from parent scaling manifest')
    init.add_argument('--shards', type=int, default=4)
    init.add_argument('--gpu-name', required=True, help='exact torch.cuda.get_device_name(0)')
    for name in ('work', 'smoke', 'report', 'promote'):
        parser = sub.add_parser(name)
        parser.add_argument('--out', type=Path, required=True)
        if name == 'work':
            parser.add_argument('--shard', type=int, required=True)
    init.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.command == 'init':
        if a.shards < 1:
            p.error('--shards must be positive')
        initialize(a)
    else:
        dict(work=work, smoke=smoke, report=report, promote=report)[a.command](a)


if __name__ == '__main__':
    main()
