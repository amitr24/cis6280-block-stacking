"""Two-stage planner sweep run by any number of independent 1-GPU workers sharing a directory.

  sweep.py smoke    one short episode per config; configs that crash are left out of the sweep
  sweep.py work     claim (config, scene) units until done: stage 1, promote the best, stage 2
  sweep.py report   print both stages (safe at any time, needs no GPU)

Promotion (fixed in advance): after stage 1, the highest mean boxes among configs within 3x the
official baseline's agent_s, PROMOTE[...] per policy, plus both baselines. Stage 2 uses new scenes,
so its numbers are not inflated by having been used for the selection.
Every episode is the official evaluate.run_episode; only make_agent is replaced.
"""
import json, os, socket, sys, time, traceback
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import configs as C

OUT = Path(os.environ['SWEEP_OUT'])
EPS, CLAIMS, FAILS = OUT/'episodes', OUT/'claims', OUT/'failures'
STALE_S = 45*60                 # a claim not refreshed for this long belongs to a dead worker
ME = str(os.environ.get('SLURM_JOB_ID') or f'{socket.gethostname()}-{os.getpid()}')   # same after a requeue
TASK = dict(target_count=4, horizon=1795, terminate_on_ground=False)


def scenes():
    from assignment.training.data.signals import scene_split
    out, s = [], C.START_SEED
    while len(out) < C.STAGE1_SCENES+C.STAGE2_SCENES:
        if scene_split(s) == 'val':
            out.append(s)
        s += 1
    return out[:C.STAGE1_SCENES], out[C.STAGE1_SCENES:]

def atomic(path, obj):
    tmp = path.with_name(f'{path.name}.{ME}.tmp')
    tmp.write_text(json.dumps(obj, indent=1)); tmp.replace(path)

def policy_for(name):
    return os.environ['SWEEP_OWN_POLICY'] if name in C.OWN else os.environ['SWEEP_POLICY']

def active():
    """Configs to run: those that passed the smoke test."""
    return [n for n in C.CONFIGS if n in set(json.loads((OUT/'smoke.json').read_text())['ok'])]

def ep_path(name, scene, ps): return EPS/f'{name}.s{scene}.p{ps}.json'
def fail_path(name, scene, ps): return FAILS/f'{name}.s{scene}.p{ps}.json'
def unit_done(name, scene):
    return all(ep_path(name, scene, p).exists() or fail_path(name, scene, p).exists() for p in C.SEEDS)

def claim(name, scene):
    """Atomically take a unit. Returns False if another live worker holds it."""
    p = CLAIMS/f'{name}.s{scene}'
    for _ in range(2):
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, ME.encode()); os.close(fd)
            return True
        except FileExistsError:
            try:
                if p.read_text() == ME:      # ours from before a requeue
                    p.touch(); return True
                if time.time()-p.stat().st_mtime < STALE_S:
                    return False
                p.unlink()
            except FileNotFoundError:
                pass
    return False


# ------------------------------------------------------------------ running episodes
def setup_gpu():
    import torch
    from assignment.training.planning import evaluate as E
    torch.set_num_threads(1)
    def make_agent(kind, checkpoint, world_model, config):
        key = (checkpoint, json.dumps(config, sort_keys=True))
        if key not in E._worker:
            E._worker.clear(); torch.cuda.empty_cache()
            kw = dict(config, world_model=world_model)
            if kw.pop('advanced', False):
                from assignment.training.planning.sweep_agent import SweepAgent as Agent
            else:
                from assignment.training.planning.agent import GoalPlanningAgent as Agent
            E._worker[key] = Agent(checkpoint, 'cuda', **kw)
        return E._worker[key]
    E.make_agent = make_agent
    return E, torch.cuda.get_device_name(0)

def run(E, name, scene, ps, task=TASK):
    r = E.run_episode(('goal', policy_for(name), os.environ['SWEEP_WM'], C.CONFIGS[name], scene, task, 128, None,
                       os.environ['SWEEP_GOALS'], ps))
    agent = next(iter(E._worker.values()))
    r['stalls'] = getattr(agent, 'stalls', None)
    return r

def smoke():
    E, gpu = setup_gpu()
    scene, ok, bad = scenes()[0][0], [], {}
    for name in C.CONFIGS:
        if name in C.OWN and not Path(policy_for(name)).exists():
            bad[name] = 'own policy checkpoint not on the cluster'; print('SKIP', name, bad[name], flush=True); continue
        try:
            r = run(E, name, scene, 0, dict(TASK, horizon=400))
            ok.append(name)
            print(f"ok   {name:26s} agent_s={r['agent_s']:5.1f} goal={r['goal_index']}/{r['goals']} stalls={r['stalls']}", flush=True)
        except Exception as e:
            bad[name] = repr(e); print('FAIL', name, flush=True); traceback.print_exc(); sys.stderr.flush()
    atomic(OUT/'smoke.json', dict(ok=ok, bad=bad, gpu=gpu))
    crashed = [n for n in bad if 'not on the cluster' not in bad[n]]
    print(f'SMOKE {len(ok)} ok, {len(crashed)} crashed, {len(bad)-len(crashed)} skipped', flush=True)
    if 'baseline' not in ok or len(crashed) > 6:
        sys.exit('SMOKE FAILED: too much is broken to spend the night on')

def run_units(E, gpu, stage, names, scene_list):
    """Claim units scene by scene (so every config progresses evenly) until all are finished."""
    bad = []        # failures since the last success
    while True:
        left = [(n, s) for s in scene_list for n in names if not unit_done(n, s)]
        if not left:
            return
        worked = False
        for name, scene in left:
            if unit_done(name, scene) or not claim(name, scene):
                continue
            worked = True
            for ps in C.SEEDS:
                if ep_path(name, scene, ps).exists():
                    continue
                try:
                    r = run(E, name, scene, ps)
                    atomic(ep_path(name, scene, ps), dict(name=name, config=C.CONFIGS[name], policy=policy_for(name), stage=stage,
                           scene=scene, seed=ps, gpu=gpu, worker=ME, episode=r))
                    bad.clear()
                    print(f"S{stage} {name} scene={scene} seed={ps} boxes={r['max_placed']} agent_s={r['agent_s']} "
                          f"goal={r['goal_index']}/{r['goals']}", flush=True)
                except Exception as e:
                    traceback.print_exc()
                    atomic(fail_path(name, scene, ps), dict(error=repr(e), worker=ME))
                    bad.append((name, scene, ps))
                    if len({n for n, _, _ in bad}) >= 3:     # several configs in a row: this node, not a config
                        for k in bad:
                            fail_path(*k).unlink(missing_ok=True)
                            (CLAIMS/f'{k[0]}.s{k[1]}').unlink(missing_ok=True)
                        sys.exit('3 configs failed in a row: this worker stops and leaves the work to the others')
                (CLAIMS/f'{name}.s{scene}').touch()
        if not worked:
            time.sleep(float(os.environ.get('SWEEP_POLL_S', 60)))   # other workers hold the remaining units

def work():
    E, gpu = setup_gpu()
    s1, s2 = scenes()
    print(f'WORKER {ME} gpu={gpu}', flush=True)
    run_units(E, gpu, 1, active(), s1)
    pick = OUT/'promoted.json'
    if not pick.exists():
        time.sleep(float(os.environ.get('SWEEP_SETTLE_S', 90)))     # let the last results show up over NFS
        tmp = OUT/f'promoted.{ME}.tmp'
        tmp.write_text(json.dumps(promote()))
        try:
            os.link(tmp, pick)           # first worker decides; the others read its list
        except FileExistsError:
            pass
        tmp.unlink()
    names = json.loads(pick.read_text())['names']
    print('PROMOTED', names, flush=True)
    run_units(E, gpu, 2, names, s2)
    print('SWEEP DONE', flush=True)


# ------------------------------------------------------------------ analysis (numpy only)
def load(stage):
    rows = {}
    for f in EPS.glob('*.json'):
        o = json.loads(f.read_text())
        if o['stage'] == stage:
            rows.setdefault(o['name'], {})[o['scene'], o['seed']] = (o['episode'], o['gpu'])
    return rows

def table(rows):
    """Per config: mean boxes etc. Differences use only (scene, seed) pairs both configs finished."""
    ref, out, rng = rows.get('baseline', {}), [], np.random.default_rng(0)
    base_t = {}
    for e, g in ref.values():
        base_t.setdefault(g, []).append(e['agent_s'])
    for name, d in rows.items():
        b = np.array([e['max_placed'] for e, _ in d.values()])
        rat = [e['agent_s']/np.mean(base_t[g]) for e, g in d.values() if g in base_t]   # same GPU model only
        r = dict(name=name, n=len(b), mean=b.mean(), ge2=(b >= 2).mean(), four=(b >= 4).mean(),
                 goal=np.mean([e['goal_index']/max(1, e['goals']-1) for e, _ in d.values()]),
                 ratio=float(np.mean(rat)) if rat else float('nan'))
        own = rows.get('own_baseline', {}) if name in C.OWN else ref
        both = sorted(set(d) & set(own))
        if both and name not in ('baseline', 'own_baseline'):
            by = {}
            for k in both:
                by.setdefault(k[0], []).append(d[k][0]['max_placed']-own[k][0]['max_placed'])
            v = np.array([np.mean(x) for x in by.values()])
            boot = rng.choice(v, (5000, len(v))).mean(1)
            r.update(diff=v.mean(), lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5))
        out.append(r)
    return sorted(out, key=lambda r: (-r['mean'], r['name']))

def promote():
    t = table(load(1))
    full = max(r['n'] for r in t)
    ok = [r for r in t if r['n'] >= .9*full and r['ratio'] <= 3 and r['name'] not in ('baseline', 'own_baseline')]
    names = ['baseline'] + (['own_baseline'] if any(r['name'] == 'own_baseline' for r in t) else [])
    names += [r['name'] for r in ok if r['name'] in C.OFFICIAL][:C.PROMOTE['official']]
    names += [r['name'] for r in ok if r['name'] in C.OWN][:C.PROMOTE['own']]
    return dict(names=names)

def report():
    for stage in (1, 2):
        t = table(load(stage))
        want = 3*(C.STAGE1_SCENES if stage == 1 else C.STAGE2_SCENES)
        print(f'\nSTAGE {stage}: {sum(r["n"] for r in t)} episodes done ({want} per config when complete)')
        if not t: continue
        print(f'{"config":26s} {"n":>4s} {"boxes":>6s} {">=2":>5s} {"4":>5s} {"goals":>6s} {"time":>6s}  gain vs same policy\'s baseline (95%)')
        for r in t:
            d = f"{r['diff']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" if 'diff' in r else ''
            print(f"{r['name']:26s} {r['n']:4d} {r['mean']:6.2f} {r['ge2']:5.0%} {r['four']:5.0%} {r['goal']:6.0%} {r['ratio']:5.2f}x"
                  f"{' ' if r['ratio'] <= 3 else '!'} {d}")
    n = len(list(FAILS.glob('*.json'))) if FAILS.exists() else 0
    print(f'\nfailed episodes: {n}   "!" = over the 3x time budget   "goals" = share of subgoals reached')

if __name__ == '__main__':
    for d in (EPS, CLAIMS, FAILS):
        d.mkdir(parents=True, exist_ok=True)
    dict(smoke=smoke, work=work, report=report)[sys.argv[1]]()
