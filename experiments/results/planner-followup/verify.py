"""Recompute summary.csv from episode records using only the standard library."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SEEDS = {0, 2, 3}
groups = defaultdict(dict)
with (ROOT / 'episodes.csv').open(newline='') as f:
    for r in csv.DictReader(f):
        group = groups[r['study'], r['planner']]
        k = int(r['scene']), int(r['seed'])
        assert k not in group and k[1] in SEEDS
        group[k] = int(r['max_placed']), float(r['agent_s'])
        assert 0 <= group[k][0] <= 4 and group[k][1] > 0

summary = []
for (study, name), d in sorted(groups.items()):
    report = json.loads((ROOT / 'reports' / (study + '.json')).read_text())
    ta = groups[study, 'baseline']
    scenes = {s for s, p in d if all((s, i) in d and (s, i) in ta for i in SEEDS)}
    keys = sorted((s, i) for s in scenes for i in SEEDS)
    assert len(keys) == (579 if len(d) >= 583 else len(d))
    if name != 'baseline':
        assert len(d) == 3 * len({s for s, _ in d})
    peak = mean(v[0] for v in d.values())
    reached = [sum(v[0] >= i for v in d.values()) for i in range(1, 5)]
    paired = mean(d[k][0] for k in keys)
    ref = mean(ta[k][0] for k in keys)
    ratio = sum(d[k][1] for k in keys) / sum(ta[k][1] for k in keys)
    results = report['results']
    row = results.get(name)
    if 'all' in results and name not in ('baseline', 'alpha50_grad_release_c128'):
        row = results['all']
    if row:
        assert abs(peak - row.get('mean', row.get('mean_peak_boxes'))) < 1e-9
        comp = row.get('vs_ta') or row.get('vs_saved_ta')
        if comp and 'ratio' in comp:
            assert abs(ratio - comp['ratio']) < 1e-8, (study, name)
            assert abs(paired - ref - comp['delta']) < 1e-8
    summary.append([study, name, len(d), peak, *reached, reached[1]/reached[0],
                    reached[2]/reached[1], len(keys), paired, ref, paired-ref, ratio])

with (ROOT / 'summary.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['study', 'planner', 'episodes', 'mean_peak', 'at_least_1', 'at_least_2',
                     'at_least_3', 'at_least_4', 'one_to_two', 'two_to_three', 'matched_episodes',
                     'matched_mean', 'matched_ta', 'delta_vs_ta', 'time_ratio'])
    writer.writerows(summary)
print(f'Checked {len(summary)} planner rows across {len(set(s for s, n in groups))} studies.')
