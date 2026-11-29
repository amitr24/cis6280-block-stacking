"""Plots for the stacking project: failure triage, policy training curves, world-model finetuning, evals.

python plots.py --triage runs/triage/*.json --train runs/df-*/train-log.jsonl \
    --onpolicy checkpoints/jepa/smwm-c3/onpolicy-train-log.jsonl --evals runs/eval-dev --out runs/plots
Every input is optional; each figure is written as a PNG into --out.
"""
import argparse
from collections import Counter
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FAILURES = ('grasp_failure', 'drop', 'collapse', 'ground_fall')
LABELS = ('success', 'tower_collapsed', 'grasp_failure_loop', 'drop_loop', 'misplaced_or_dropped',
          'timeout_while_carrying', 'stalled_no_attempt', 'other')
plt.rcParams.update({'figure.dpi': 120, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': .3, 'font.size': 10})


def name_of(path, data):
    meta = data['meta']
    pp = Path(meta['policy']) if meta.get('policy') else None
    pol = (pp.parent.name + ('' if pp.stem == 'policy' else f' {pp.stem}')) if pp and meta['agent'] in ('df', 'goal') else ''
    return f"{meta['agent']}{(': ' + pol) if pol else ''}"


def save(fig, out, name):
    fig.tight_layout()
    path = Path(out) / name
    fig.savefig(path)
    plt.close(fig)
    print('wrote', path)


def triage_plots(paths, out):
    runs = []
    for p in paths:
        d = json.loads(Path(p).read_text())
        runs.append((name_of(p, d), d['episodes']))
    names = [n for n, _ in runs]
    x = np.arange(1, 5)
    width = .8 / len(runs)

    # 1. Reach funnel: share of episodes reaching at least k boxes.
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (n, eps) in enumerate(runs):
        vals = [np.mean([e['max_placed'] >= k for e in eps]) * 100 for k in x]
        bars = ax.bar(x + (i - (len(runs) - 1) / 2) * width, vals, width, label=f"{n} (mean {np.mean([e['max_placed'] for e in eps]):.2f})")
        ax.bar_label(bars, fmt='%.0f', fontsize=8)
    ax.set_xticks(x, ['>=1 box', '>=2 boxes', '>=3 boxes', 'all 4'])
    ax.set_ylabel('% of episodes')
    ax.set_ylim(0, 110)
    ax.set_title('How far each agent stacks')
    ax.legend(fontsize=8)
    save(fig, out, 'triage_1_funnel.png')

    # 2. Conditional success per box: P(reach k | reached k-1). Shows where the cliff is.
    fig, ax = plt.subplots(figsize=(8, 4))
    for n, eps in runs:
        rates = []
        for k in x:
            tried = [e for e in eps if e['max_placed'] >= k - 1]
            rates.append(100 * np.mean([e['max_placed'] >= k for e in tried]) if tried else np.nan)
        ax.plot(x, rates, marker='o', label=n)
        for k, r in zip(x, rates):
            if not np.isnan(r):
                ax.annotate(f'{r:.0f}', (k, r), textcoords='offset points', xytext=(0, 6), ha='center', fontsize=8)
    ax.set_xticks(x, ['box 1', 'box 2 | 1', 'box 3 | 2', 'box 4 | 3'])
    ax.set_ylabel('% success given the previous box')
    ax.set_ylim(0, 110)
    ax.set_title('Where the agent falls off: success at each box, given it got the one before')
    ax.legend(fontsize=8)
    save(fig, out, 'triage_2_per_box_success.png')

    # 3. Why episodes stopped short of 4.
    fig, ax = plt.subplots(figsize=(9, 1 + .6 * len(runs)))
    left = np.zeros(len(runs))
    colors = plt.cm.tab10(np.arange(len(LABELS)))
    for j, lab in enumerate(LABELS):
        vals = np.array([100 * sum(e['label'] == lab for e in eps) / len(eps) for _, eps in runs])
        if vals.any():
            ax.barh(names, vals, left=left, color=colors[j], label=lab)
            for i, v in enumerate(vals):
                if v >= 6:
                    ax.text(left[i] + v / 2, i, f'{v:.0f}', ha='center', va='center', fontsize=8, color='white')
            left += vals
    ax.set_xlabel('% of episodes')
    ax.set_xlim(0, 100)
    ax.set_title('Why each episode stopped making progress')
    ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc='upper left')
    save(fig, out, 'triage_3_why_stopped.png')

    # 4. Failure events per episode while working on each box.
    fig, axes = plt.subplots(1, len(runs), figsize=(4 * len(runs), 3.6), squeeze=False, sharey=True)
    for ax, (n, eps) in zip(axes[0], runs):
        mat = np.zeros((len(FAILURES), 4))
        for k in x:
            tried = [e for e in eps if e['max_placed'] >= k - 1]
            c = Counter()
            for e in tried:
                lo = e['reach_steps'][k - 2] if k > 1 and e['reach_steps'][k - 2] else 0
                hi = e['reach_steps'][k - 1] or e['steps']
                c.update(v['event'] for v in e['events'] if lo <= v['step'] < hi and v['event'] in FAILURES)
            mat[:, k - 1] = [c[f] / max(1, len(tried)) for f in FAILURES]
        im = ax.imshow(mat, cmap='Reds', vmin=0, vmax=max(1, mat.max()))
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, f'{v:.1f}', ha='center', va='center', fontsize=8)
        ax.set_xticks(range(4), ['box 1', 'box 2', 'box 3', 'box 4'])
        ax.set_yticks(range(len(FAILURES)), FAILURES)
        ax.set_title(n, fontsize=9)
        ax.grid(False)
    fig.suptitle('Failure events per episode while working on each box')
    save(fig, out, 'triage_4_failure_heatmap.png')

    # 5. Time spent per box (control steps), against the 1,795-step budget.
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (n, eps) in enumerate(runs):
        med = []
        for k in x:
            d = [e['reach_steps'][k - 1] - (e['reach_steps'][k - 2] if k > 1 else 0) for e in eps
                 if e['reach_steps'][k - 1] is not None and (k == 1 or e['reach_steps'][k - 2] is not None)]
            med.append(np.median(d) if d else 0)
        ax.bar(x + (i - (len(runs) - 1) / 2) * width, med, width, label=n)
    ax.axhline(1795 / 4, ls='--', c='gray')
    ax.text(4.45, 1795 / 4, 'budget / 4', va='bottom', ha='right', fontsize=8, color='gray')
    ax.set_xticks(x, ['box 1', 'box 2', 'box 3', 'box 4'])
    ax.set_ylabel('median control steps (10 / s)')
    ax.set_title('Time to place each box (episodes that placed it)')
    ax.legend(fontsize=8)
    save(fig, out, 'triage_5_time_per_box.png')

    # 6. Placement precision: offset from the box underneath.
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, 60, 31)
    for n, eps in runs:
        offs = [p['offset_mm'] for e in eps for p in e['placements'] if p['on'] >= 0]
        if offs:
            ax.hist(offs, bins=bins, histtype='step', lw=2, density=True, label=f'{n} (median {np.median(offs):.1f} mm)')
    ax.set_xlabel('XY offset from the supporting box centre (mm)')
    ax.set_ylabel('density')
    ax.set_title('Stacking precision')
    ax.legend(fontsize=8)
    save(fig, out, 'triage_6_stack_offset.png')


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def smooth(v, k=10):
    v = np.asarray(v, float)
    return np.convolve(v, np.ones(k) / k, mode='valid') if len(v) > k else v


def train_plots(paths, out):
    runs = [(Path(p).parent.name, read_jsonl(p)) for p in paths]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for n, rows in runs:
        tr = [r for r in rows if 'loss' in r]
        ev = [r for r in rows if 'eval' in r]
        steps = [r['step'] for r in tr]
        if tr:
            s = smooth([r['loss'] for r in tr])
            axes[0, 0].plot(steps[len(steps) - len(s):], s, label=n)
            axes[1, 1].plot(steps, [r['grad_norm'] for r in tr], alpha=.6, label=n)
        if ev:
            es = [r['step'] for r in ev]
            axes[0, 1].plot(es, [r['eval']['val_loss'] for r in ev], marker='o', label=n)
            for key, ls in (('mse_h16_lag0_first', '-'), ('mse_h16_lag0_all', '--')):
                if key in ev[0]['eval']:
                    axes[1, 0].plot(es, [r['eval'][key] for r in ev], ls=ls, marker='.', label=f'{n} {key[4:]}')
    for ax, title in zip(axes.flat, ('train flow-matching loss (smoothed)', 'val flow-matching loss',
                                     'val action MSE of sampled chunks (z-scored units)', 'grad norm (clipped at 1)')):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('step')
        ax.legend(fontsize=7)
    axes[0, 0].set_yscale('log')
    fig.suptitle('Stage 3 policy training')
    save(fig, out, 'train_policy_curves.png')


def onpolicy_plots(path, out):
    rows = read_jsonl(path)
    ev = [r for r in rows if 'eval' in r]
    tr = [r for r in rows if 'loss' in r]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    if tr:
        axes[0].plot([r['step'] for r in tr], smooth([r['loss'] for r in tr], 1), alpha=.7, label='train loss')
    es = [r['step'] for r in ev]
    for h in ('h1', 'h4', 'h16'):
        axes[0].plot(es, [r['eval'][h] for r in ev], marker='.', label=f'val MSE {h}')
    axes[0].set_yscale('log')
    axes[0].set_title('Rollout MSE (latent units)')
    axes[1].plot(es, [100 * r['eval']['agree'] for r in ev], marker='o', c='C2')
    axes[1].set_title('Top-1 agreement with the simulator (%)')
    axes[2].plot(es, [r['eval']['regret'] for r in ev], marker='o', c='C3')
    axes[2].set_title('Normalized ranking regret (lower is better)')
    for ax in axes:
        ax.set_xlabel('step')
    axes[0].legend(fontsize=7)
    fig.suptitle('Stage 4 on-policy predictor finetuning')
    save(fig, out, 'train_worldmodel_onpolicy.png')


def eval_plots(folder, out):
    reports = [json.loads(p.read_text()) for p in sorted(Path(folder).glob('*.json'))]
    if not reports:
        return
    label = lambda q: Path(q).parent.name + ('' if Path(q).stem == 'policy' else f' {Path(q).stem}')  # noqa: E731
    names = [f"{label(r['policy'])}\n[{r['kind']}] seed {r['sample_seed']}" for r in reports]
    means = [r['summary']['mean_max_placed'] for r in reports]
    sds = [np.std([e['max_placed'] for e in r['episodes']]) / np.sqrt(len(r['episodes'])) for r in reports]
    fig, axes = plt.subplots(1, 2, figsize=(12, 1.5 + .5 * len(reports)))
    y = np.arange(len(reports))
    axes[0].barh(y, means, xerr=[1.96 * s for s in sds], color='C0', alpha=.8)
    for i, m in enumerate(means):
        axes[0].text(m + .03, i, f'{m:.2f}', va='center', fontsize=8)
    axes[0].set_yticks(y, names, fontsize=8)
    axes[0].set_xlabel('mean boxes stacked (95% CI)')
    for k in range(1, 5):
        axes[1].scatter([100 * r['summary']['reached'][f'placed>={k}'] for r in reports], y, label=f'>={k}', s=30)
    axes[1].set_yticks(y, [''] * len(y))
    axes[1].set_xlabel('% of episodes reaching at least k boxes')
    axes[1].legend(fontsize=8, ncol=4, loc='lower right')
    fig.suptitle(f"Closed-loop evaluation ({reports[0]['summary']['episodes']} scenes)")
    save(fig, out, f'eval_summary_{Path(folder).name}.png')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--triage', nargs='*', default=[])
    p.add_argument('--train', nargs='*', default=[])
    p.add_argument('--onpolicy', default=None)
    p.add_argument('--evals', nargs='*', default=[])
    p.add_argument('--out', default='plots')
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    expand = lambda xs: sorted({f for x in xs for f in glob.glob(x)})  # noqa: E731
    if expand(a.triage):
        triage_plots(expand(a.triage), a.out)
    if expand(a.train):
        train_plots(expand(a.train), a.out)
    if a.onpolicy and Path(a.onpolicy).exists():
        onpolicy_plots(a.onpolicy, a.out)
    for folder in a.evals:
        if Path(folder).is_dir():
            eval_plots(folder, a.out)


if __name__ == '__main__':
    main()
