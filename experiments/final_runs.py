"""Final training + official evaluation on a multi-GPU machine (e.g. a GCP VM with 4 T4s).

GPU 0 trains; the other GPUs evaluate, so both run at the same time. Every step saves to
RESULTS and skips finished work, so after a crash or disconnect you run the same command again.
Run each long command inside tmux.

  python experiments/final_runs.py setup        # weights, subgoals, current policy check, 13 GB training data
  python experiments/final_runs.py bench        # training speed on this GPU -> how many steps fit
  python experiments/final_runs.py sigma        # released low-noise vs all-demonstration policy (picks --max-sigma)
  python experiments/final_runs.py train --steps 60000          # GPU 0, foreground (own tmux window)
  python experiments/final_runs.py safety       # official run 1 (current policy + planner) and run 2 (baseline, compute check)
  python experiments/final_runs.py status       # training progress + official runs progress
  python experiments/final_runs.py pick         # long-trained vs current policy on 100 scenes, writes the choice
  python experiments/final_runs.py final        # run 4 (if the new policy won) and run 3 (Experiment A, no planner)
  python experiments/final_runs.py summary      # merged reports, table, compute ratio, paired comparisons, points
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')

WORK = Path(os.environ.get('FINAL_WORK', Path.home() / 'cis6280-final'))
W, DATASET, RESULTS = WORK / 'weights', WORK / 'dataset', WORK / 'results'
WM = W / 'smwm-c3' / 'model.pt'
BASE_LOW = W / 'df-smwm-c1-sigma04' / 'policy.pt'
BASE_ALL = W / 'df-smwm-c1' / 'policy.pt'
GOALS = W / 'scripted-val300-every80' / 'goals.npz'
CURRENT = W / 'df-c2-state-s0.04-20k' / 'policy.pt'      # folder name = run name in evaluate.py reports
CACHE = DATASET / 'derived' / 'jepa-cache-4cube-20k'
LATENTS = DATASET / 'derived' / 'latents-smwm-c3'
MODELS, DATA = 'YongYong/cis6280-stack-world-models-v2', 'YongYong/cis6280-stack-datasets-v2'
GOAL_CFG = '{"candidates":16,"generate":16,"execute":1,"tau":0.25}'
DF_CFG = '{"generate":16,"execute":1}'
SAMPLE_SEEDS = [0, 2, 3]
CHUNK = 50


def n_gpus():
    try:
        out = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return 1
    return max(1, len([l for l in out.splitlines() if l.startswith('GPU')]))


def eval_gpus():
    """GPUs for evaluation: all but GPU 0 (training) when there are several."""
    g = os.environ.get('EVAL_GPUS')
    if g:
        return g
    n = n_gpus()
    return ','.join(map(str, range(1, n) if n > 1 else [0]))


def eval_workers():
    """One worker per core, minus a few for training and the OS; override with EVAL_WORKERS."""
    return int(os.environ.get('EVAL_WORKERS', max(2, (os.cpu_count() or 4) - 4)))


def val_scenes():
    from assignment.training.data.signals import scene_split
    out, s = [], 100000
    while len(out) < 300:
        if scene_split(s) == 'val':
            out.append(s)
        s += 1
    assert out[0] == 100035
    return out


VAL = None


def evaluate(ckpt, kind, start, scenes, sample_seed, out_dir):
    cmd = [sys.executable, '-m', 'assignment.training.planning.evaluate', str(ckpt), '--world-model', str(WM),
           '--scenes', str(scenes), '--start-seed', str(start), '--target-count', '4', '--horizon', '1795',
           '--sample-seeds', str(sample_seed), '--configs', GOAL_CFG if kind == 'goal' else DF_CFG,
           '--gpus', eval_gpus(), '--workers', str(eval_workers()), '--out-dir', str(out_dir)]
    if kind == 'goal':
        cmd += ['--kind', 'goal', '--goals', str(GOALS)]
    subprocess.run(cmd, check=True, cwd=ROOT)


def run_chunks(run, ckpt, kind, sample_seeds=SAMPLE_SEEDS, scene_range=(0, 300)):
    """Official-protocol run, CHUNK scenes per evaluate.py call; finished chunks (marker files) are skipped."""
    out = RESULTS / 'official' / run
    out.mkdir(parents=True, exist_ok=True)
    total = len(sample_seeds) * (scene_range[1] - scene_range[0])
    for seed in sample_seeds:
        for lo in range(scene_range[0], scene_range[1], CHUNK):
            n = min(CHUNK, scene_range[1] - lo)
            marker = out / f'.done-seed{seed}-start{VAL[lo]}-n{n}'
            if marker.exists():
                continue
            print(f'[{run}] seed {seed}, scenes {lo}-{lo + n - 1}', flush=True)
            t0 = time.time()
            evaluate(ckpt, kind, VAL[lo], n, seed, out)
            marker.write_text(str(round(time.time() - t0)))
            done = list(out.glob('.done-*'))
            n_done = sum(int(m.name.rsplit('-n', 1)[1]) for m in done)
            per_scene = sum(float(m.read_text()) for m in done) / n_done
            print(f'[{run}] {n_done}/{total} episodes, {per_scene:.0f} s per scene, '
                  f'about {(total - n_done) * per_scene / 3600:.1f} h left', flush=True)
    print(f'[{run}] done', flush=True)


def episodes(folder):
    """{(sample_seed, scene): episode} from every evaluate.py report in a folder (merged files ignored)."""
    eps = {}
    for p in sorted(Path(folder).rglob('*.json')):
        if '.merged-' in p.name:
            continue
        r = json.loads(p.read_text())
        for e in r['episodes']:
            eps[(r['sample_seed'], e['scene_seed'])] = e
    return eps


def mean_boxes(eps):
    return float(np.mean([e['max_placed'] for e in eps.values()])) if eps else float('nan')


def paired(a, b, label):
    keys = sorted(set(a) & set(b))
    if not keys:
        print(label, ': no shared episodes yet')
        return None
    d = np.array([a[k]['max_placed'] - b[k]['max_placed'] for k in keys])
    rng = np.random.default_rng(0)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f'{label}: {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] on {len(d)} episodes; '
          f'better/same/worse {(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()}')
    return d.mean(), lo, hi


# ---- training bookkeeping (resumed parts live in <out>/resumed-<N>, continuing from step N) ----

def train_dir():
    cfg = json.loads((RESULTS / 'train-config.json').read_text())
    return RESULTS / 'train' / cfg['tag'], cfg


def _parts(out):
    for p in out.rglob('step-*.pt'):
        off = int(p.parent.name.split('-')[1]) if p.parent.name.startswith('resumed-') else 0
        yield off + int(p.stem.split('-')[1]), p


def latest_step(out):
    f = out / 'train-state.pt'
    if f.exists():
        import torch
        return torch.load(f, map_location='cpu', weights_only=False)['step']
    return max((s for s, _ in _parts(out)), default=0)


def latest_checkpoint(out):
    return max(_parts(out), default=(0, None))[1]


def final_policy(out, steps):
    import torch
    for p in out.rglob('policy.pt'):
        off = int(p.parent.name.split('-')[1]) if p.parent.name.startswith('resumed-') else 0
        if off + torch.load(p, map_location='cpu', weights_only=False).get('info', {}).get('step', 0) >= steps:
            return p
    return None


def training_alive(out):
    return subprocess.run(['pgrep', '-f', f'train_policy.*{out}'], capture_output=True).returncode == 0


# ---- commands ----

def cmd_setup(args):
    from huggingface_hub import hf_hub_download, snapshot_download

    def fetch(repo, filename, dest, repo_type):
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not (dest.exists() and dest.stat().st_size > 0):
            print('downloading', filename, flush=True)
            shutil.copyfile(hf_hub_download(repo, filename, repo_type=repo_type), dest)

    fetch(MODELS, 'jepa/smwm-c3/model.pt', WM, 'model')
    fetch(MODELS, 'policy/df-smwm-c1-sigma04/policy.pt', BASE_LOW, 'model')
    fetch(MODELS, 'policy/df-smwm-c1/policy.pt', BASE_ALL, 'model')
    fetch(DATA, 'goals/scripted-val300-every80/goals.npz', GOALS, 'dataset')
    if not CURRENT.exists():
        src = Path(args.policy).expanduser() if args.policy else None
        if not (src and src.exists()):
            sys.exit(f'Our current policy is missing. Copy it to the VM and run: '
                     f'python experiments/final_runs.py setup --policy ~/policy.pt')
        CURRENT.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, CURRENT)
    if not (LATENTS / 'latents.f16').exists() or not (CACHE / 'actions.f32').exists():
        print('downloading derived training data (~13 GB)', flush=True)
        snapshot_download(DATA, repo_type='dataset', local_dir=DATASET, allow_patterns=['derived/*'], max_workers=8)
    print('ready in', WORK, '| GPUs:', n_gpus(), '| evaluation on GPUs', eval_gpus(), 'with', eval_workers(), 'workers')


def precision():
    """bf16 where the GPU has it natively (auto), else float16 with loss scaling (T4, V100, ...)."""
    import torch
    return 'auto' if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False) else 'fp16'


def train_cmd(out, steps, max_sigma, save_every=5000):
    cmd = [sys.executable, '-m', 'assignment.training.training.train_policy', '--cache', str(CACHE),
           '--latents', str(LATENTS), '--out', str(out), '--context', '2', '--state',
           '--steps', str(steps), '--eval-every', '10000', '--save-every', str(save_every),
           '--precision', precision(), '--resume']
    if (ROOT / 'assets' / 'hand_constants.json').exists():   # --state without needing MuJoCo
        cmd += ['--hand-constants', str(ROOT / 'assets' / 'hand_constants.json')]
    if max_sigma is not None:
        cmd += ['--max-sigma', str(max_sigma)]
    return cmd


def cmd_bench(args):
    out = WORK / 'bench'
    shutil.rmtree(out, ignore_errors=True)
    cmd = train_cmd(out, 400, 0.04, save_every=400)
    cmd[cmd.index('--eval-every') + 1] = '400'
    print('training 400 steps on GPU 0 (loading data takes a few minutes first)...', flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES='0'))
    rows = [json.loads(l) for l in (out / 'train-log.jsonl').read_text().splitlines() if l.strip()]
    sps = float(np.median([r['steps_per_s'] for r in rows[1:]] or [rows[-1]['steps_per_s']]))
    print(f'\n{sps:.2f} steps/s on this GPU (with no evaluation running alongside)')
    for hours in (8, 12, 16, 24):
        print(f'  {hours:2d} h -> about {int(sps * hours * 3600 * 0.9 / 10000) * 10000:,} steps')
    print('For comparison, our current policy trained 20,000 steps; the released ones 200,000.')
    shutil.rmtree(out, ignore_errors=True)


def cmd_sigma(args):
    dev = RESULTS / 'dev-sigma'
    by = {}
    for ckpt in (BASE_LOW, BASE_ALL):
        sub = dev / ckpt.parent.name
        if not (sub / '.done').exists():
            sub.mkdir(parents=True, exist_ok=True)
            evaluate(ckpt, 'df', VAL[0], 100, 0, sub)
            (sub / '.done').write_text('ok')
        by[ckpt.parent.name] = episodes(sub)
        print(ckpt.parent.name, round(mean_boxes(by[ckpt.parent.name]), 2))
    res = paired(by['df-smwm-c1'], by['df-smwm-c1-sigma04'], 'all demonstrations minus low-noise only')
    choice = None if (res and res[1] > 0) else 0.04
    (RESULTS / 'sigma-choice.json').write_text(json.dumps(dict(max_sigma=choice)))
    print('max-sigma for training:', choice if choice is not None else 'none (all demonstrations)')


def cmd_train(args):
    if args.max_sigma == 'auto':
        f = RESULTS / 'sigma-choice.json'
        max_sigma = json.loads(f.read_text())['max_sigma'] if f.exists() else 0.04
    else:
        max_sigma = None if args.max_sigma == 'none' else float(args.max_sigma)
    cfg_file = RESULTS / 'train-config.json'
    if cfg_file.exists():
        out, cfg = train_dir()
        if (cfg['steps'], cfg['max_sigma']) != (args.steps, max_sigma):
            print(f'note: keeping the existing training run {cfg["tag"]} (steps {cfg["steps"]}, max-sigma '
                  f'{cfg["max_sigma"]}); delete {cfg_file} to start a different one')
        steps, max_sigma = cfg['steps'], cfg['max_sigma']
    else:
        steps = args.steps
        tag = f'df-c2-state-s{max_sigma if max_sigma is not None else "all"}-{steps // 1000}k'
        RESULTS.mkdir(parents=True, exist_ok=True)
        cfg_file.write_text(json.dumps(dict(tag=tag, steps=steps, max_sigma=max_sigma)))
        out, _ = train_dir()
    out.mkdir(parents=True, exist_ok=True)
    if training_alive(out):
        sys.exit(f'training is already running (step {latest_step(out)})')
    if (out / 'policy.pt').exists():
        print('training already finished:', out / 'policy.pt')
        return
    done = latest_step(out)
    if done:
        print(f'resuming exactly from the saved training state at step {done}')
    cmd = train_cmd(out, steps, max_sigma)
    print('training on GPU 0:', ' '.join(cmd[2:]), flush=True)
    with open(out / 'stdout.log', 'a') as log:
        log.write(f'\n=== {time.ctime()} {" ".join(cmd[2:])}\n')
    p = subprocess.Popen(cmd, cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES='0'),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(out / 'stdout.log', 'a') as log:
        for line in p.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
    sys.exit(p.wait())


def cmd_status(args):
    if (RESULTS / 'train-config.json').exists():
        out, cfg = train_dir()
        rows = [json.loads(l) for p in sorted(out.rglob('train-log.jsonl')) for l in p.read_text().splitlines() if l.strip()]
        print(f'training {cfg["tag"]}: alive {training_alive(out)}, latest checkpoint step {latest_step(out)} of {cfg["steps"]}')
        if rows:
            sps = float(np.median([r['steps_per_s'] for r in rows[-20:]]))
            ev = [r for r in rows if 'eval' in r]
            print(f'  {sps:.2f} steps/s, about {(cfg["steps"] - latest_step(out)) / max(sps, 1e-6) / 3600:.1f} h left'
                  + (f'; last val loss {ev[-1]["eval"]["val_loss"]:.4f}' if ev else ''))
            try:
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                tr = [r for r in rows if 'loss' in r]
                fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
                ax[0].plot(range(len(tr)), [r['loss'] for r in tr], lw=.8)
                ax[0].set_yscale('log'); ax[0].set_title('train loss (logged every 100 steps)')
                if ev:
                    ax[1].plot(range(len(ev)), [r['eval']['val_loss'] for r in ev], 'o-'); ax[1].set_title('val loss (every 10k steps)')
                fig.savefig(RESULTS / 'training_curves.png', dpi=120, bbox_inches='tight')
                print('  curves:', RESULTS / 'training_curves.png')
            except Exception as e:
                print('  (no plot:', e, ')')
    else:
        print('training not started')
    for folder in sorted((RESULTS / 'official').glob('*')):
        n = sum(int(m.name.rsplit('-n', 1)[1]) for m in folder.glob('.done-*'))
        print(f'official {folder.name}: {n} episodes done, mean {mean_boxes(episodes(folder)):.2f} boxes')


def cmd_safety(args):
    run_chunks('1-current-goal', CURRENT, 'goal')
    run_chunks('2-baseline-goal', BASE_LOW, 'goal', sample_seeds=[0], scene_range=(0, 50))


def cmd_pick(args):
    out, cfg = train_dir()
    ckpt = Path(args.checkpoint) if args.checkpoint else (final_policy(out, cfg['steps']) or latest_checkpoint(out))
    if training_alive(out) and not args.checkpoint:
        print('note: training is still running; comparing its latest checkpoint, step', latest_step(out))
    current = {k: e for k, e in episodes(RESULTS / 'official' / '1-current-goal').items() if k[0] == 0 and k[1] in VAL[:100]}
    if len(current) < 100:
        sub = RESULTS / 'dev-long' / 'current'
        if not (sub / '.done').exists():
            sub.mkdir(parents=True, exist_ok=True)
            evaluate(CURRENT, 'goal', VAL[0], 100, 0, sub)
            (sub / '.done').write_text('ok')
        current = episodes(sub)
    sub = RESULTS / 'dev-long' / f'{ckpt.parent.name}-{ckpt.stem}'
    if not (sub / '.done').exists():
        sub.mkdir(parents=True, exist_ok=True)
        evaluate(ckpt, 'goal', VAL[0], 100, 0, sub)
        (sub / '.done').write_text('ok')
    eps = episodes(sub)
    print(f'{ckpt}: {mean_boxes(eps):.2f} boxes vs current {mean_boxes(current):.2f} (100 scenes, seed 0, planner)')
    res = paired(eps, current, 'long-trained minus current')
    new = bool(res and res[0] > 0.05 and res[1] > -0.1)
    final = ckpt if (new or args.force_new) else CURRENT
    if args.force_current:
        final = CURRENT
    (RESULTS / 'final-choice.json').write_text(json.dumps(dict(final=str(final), compared=str(ckpt),
                                                                gain=res and res[0], ci=res and [res[1], res[2]])))
    print('FINAL policy:', final, '(override with --force-new / --force-current)')


def final_choice():
    f = RESULTS / 'final-choice.json'
    return Path(json.loads(f.read_text())['final']) if f.exists() else CURRENT


def cmd_final(args):
    final = final_choice()
    if final != CURRENT:
        run_chunks('4-final-goal', final, 'goal')
    run_chunks('3-final-df', final, 'df')


def merge(run):
    from assignment.training.planning.evaluate import summarize
    folder = RESULTS / 'official' / run
    by_seed = {}
    for p in sorted(folder.glob('*.json')):
        if '.merged-' in p.name:
            continue
        r = json.loads(p.read_text())
        by_seed.setdefault(r['sample_seed'], []).append((p.name, r))
    for seed, items in by_seed.items():
        eps = {e['scene_seed']: e for _, r in items for e in r['episodes']}
        eps = [eps[s] for s in VAL if s in eps]
        summary = summarize(eps, 4)
        summary['mean_max_placed'] = float(np.mean([e['max_placed'] for e in eps]))
        f = items[0][1]
        report = dict(code=f['code'], kind=f['kind'], policy=f['policy'], world_model=f['world_model'], config=f['config'],
                      split=f['split'], goals=f['goals'], sample_seed=seed, seeds=[eps[0]['scene_seed'], eps[-1]['scene_seed']],
                      task=f['task'], summary=summary, wall_s=round(sum(r['wall_s'] for _, r in items), 1),
                      episodes=eps, merged_from=[n for n, _ in items])
        (folder / f'{run}.merged-seed{seed}.json').write_text(json.dumps(report, indent=1))


def cmd_summary(args):
    from assignment.training.planning.evaluate import summarize
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    table, lines = {}, []
    say = lambda s='': (print(s), lines.append(s))
    for folder in sorted((RESULTS / 'official').glob('*')):
        merge(folder.name)
        eps = episodes(folder)
        if eps:
            s = summarize(list(eps.values()), 4)
            table[folder.name] = dict(episodes=len(eps), mean=mean_boxes(eps), reached=s['reached'],
                                      agent_s=float(np.mean([e['agent_s'] for e in eps.values()])))
    say(f'GPU: {gpu}; evaluation GPUs {eval_gpus()}, {eval_workers()} workers')
    say(f'{"run":16s} {"eps":>5s} {"mean":>6s} {">=1":>5s} {">=2":>5s} {">=3":>5s} {"4":>5s} {"agent_s":>8s}')
    for run, r in table.items():
        q = r['reached']
        say(f'{run:16s} {r["episodes"]:5d} {r["mean"]:6.2f} '
            + ' '.join(f'{100 * q[f"placed>={k}"]:4.0f}%' for k in range(1, 5)) + f' {r["agent_s"]:8.0f}')
    say('published baselines (300 x 3): policy only 1.27, baseline planner 1.41;  900 episodes = complete')
    off = RESULTS / 'official'
    official = '1-current-goal' if final_choice() == CURRENT else '4-final-goal'
    if (off / official).exists() and (off / '2-baseline-goal').exists():
        a, b = episodes(off / official), episodes(off / '2-baseline-goal')
        shared = sorted(set(a) & set(b))
        if shared:
            ratio = np.mean([a[k]['agent_s'] for k in shared]) / np.mean([b[k]['agent_s'] for k in shared])
            say(f'\ncompute ratio, {official} vs baseline planner on {len(shared)} shared episodes: {ratio:.2f}x (limit 3x)')
            r = paired(a, b, f'{official} minus baseline planner (same GPU)')
            if r:
                lines.append(f'{official} minus baseline planner: {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]')
    if (off / official).exists() and (off / '3-final-df').exists():
        r = paired(episodes(off / official), episodes(off / '3-final-df'), 'Experiment A: with minus without planner')
        if r:
            lines.append(f'Experiment A (with minus without planner): {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]')
    if official in table:
        m = table[official]['mean']
        say(f'\nofficial run: {official}; performance points if final: 10 + 10 x ({m:.2f} - 1.41) = '
            f'{min(20, max(0, round(10 + 10 * (m - 1.41))))}  ({table[official]["episodes"]} of 900 episodes)')
    (RESULTS / 'summary.json').write_text(json.dumps(dict(gpu=gpu, official=official, runs=table), indent=1))
    (RESULTS / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('saved', RESULTS / 'summary.json', 'and summary.txt')


def main():
    global VAL
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('setup'); s.add_argument('--policy', help='our current 20k policy.pt, if not set up yet')
    sub.add_parser('bench'); sub.add_parser('sigma'); sub.add_parser('safety'); sub.add_parser('status')
    t = sub.add_parser('train')
    t.add_argument('--steps', type=int, required=True)
    t.add_argument('--max-sigma', default='auto', help='auto (from the sigma step), none, or a number')
    k = sub.add_parser('pick')
    k.add_argument('--checkpoint', help='compare this checkpoint instead of the training run\'s latest')
    k.add_argument('--force-new', action='store_true'); k.add_argument('--force-current', action='store_true')
    sub.add_parser('final'); sub.add_parser('summary')
    args = p.parse_args()
    os.chdir(ROOT)
    VAL = val_scenes()
    globals()[f'cmd_{args.cmd}'](args)


if __name__ == '__main__':
    main()
