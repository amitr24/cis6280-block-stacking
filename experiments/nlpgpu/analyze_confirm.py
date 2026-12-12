"""Summarise the confirmation round (runs/confirm10/<config>/individual/*.json).

  python analyze_confirm.py              # the 10 new scenes only
  python analyze_confirm.py --with-screen  # also pool the 3 screen scenes (13 scenes) for configs in both

Prints per-config mean peak boxes, per-seed means, 4-box rate, agent_s and its ratio to
baseline (3x budget), and the paired difference vs baseline with a 95% bootstrap CI that
resamples scenes (policy seeds on one scene are not independent).
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

BASE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--with-screen', action='store_true')
ap.add_argument('--out', default=str(BASE / 'runs/confirm10'))
args = ap.parse_args()

def load(root, source):
    rows = []
    for f in Path(root).glob('*/individual/*.json') if source == 'confirm' else Path(root).glob('*.json'):
        o = json.loads(f.read_text()); e = o['episode']
        rows.append(dict(config=o['name'], seed=o['sample_seed'], scene=o['scene_seed'], source=source,
                         boxes=e['max_placed'], agent_s=e['agent_s']))
    return rows

rows = load(args.out, 'confirm')
for g in sorted(Path(args.out).glob('*/gpu.txt')):
    print(f'{g.parent.name:18s} {g.read_text().strip()}')
df = pd.DataFrame(rows)
assert len(df), f'no episodes under {args.out}'
if args.with_screen:
    s = pd.DataFrame(load(BASE / 'runs/planner_screen_1gpu/individual', 'screen'))
    df = pd.concat([df, s[s.config.isin(df.config.unique())]], ignore_index=True)
assert not df.duplicated(['config', 'seed', 'scene']).any()

print(f'\n{df.scene.nunique()} scenes, {len(df)} episodes')
s = df.groupby('config').agg(episodes=('boxes', 'size'), mean_boxes=('boxes', 'mean'),
                             four_box=('boxes', lambda b: (b >= 4).mean()), agent_s=('agent_s', 'mean'))
if 'baseline' in s.index:
    s['ratio'] = s.agent_s / s.loc['baseline', 'agent_s']
    s['within_3x'] = s.ratio <= 3
print(s.sort_values('mean_boxes', ascending=False).round(3).to_string())
print('\nmean boxes by policy seed')
print(df.pivot_table(index='config', columns='seed', values='boxes', aggfunc='mean').round(2).to_string())

if 'baseline' in s.index:
    wide = df.pivot_table(index=['scene', 'seed'], columns='config', values='boxes')
    diff = wide.subtract(wide['baseline'], axis=0).drop(columns='baseline')
    per_scene = diff.groupby(level='scene').mean()  # one number per scene and config
    rng = np.random.default_rng(0)
    print('\npaired difference vs baseline (boxes), 95% CI by resampling scenes')
    for c in per_scene:
        v = per_scene[c].dropna().to_numpy()
        boot = rng.choice(v, (10000, len(v))).mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        wins = (v > 0).sum(), (v < 0).sum()
        print(f'  {c:18s} {v.mean():+.2f}  [{lo:+.2f}, {hi:+.2f}]  scenes better/worse: {wins[0]}/{wins[1]} of {len(v)}')
