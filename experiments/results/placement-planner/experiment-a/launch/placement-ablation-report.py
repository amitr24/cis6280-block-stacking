import json
import random
from statistics import mean
from pathlib import Path

root=Path('runs')
out=root/'placement-ablation-187754'
def load(paths):
    rows={}
    for path in paths:
        report=json.loads(path.read_text())
        for e in report['episodes']:
            key=e['scene_seed'], report['sample_seed']
            assert key not in rows
            rows[key]=e
    return rows
full=load((root/'placement900-187564').glob('*/p.*.json'))
scenes=sorted({s for s,_ in full})[64:96]
keys=[(s,p) for s in scenes for p in (0,2,3)]
assert len(keys)==96
ta={}
for s,p in keys:
    f=root/'plan3-adaptive-900'/'episodes'/f'baseline.s{s}.p{p}.json'
    if f.exists():
        row=json.loads(f.read_text())
        assert row['hardware']['gpu']=='NVIDIA RTX A6000'
        ta[s,p]=row['episode']['agent_s']
assert ta
def stats(rows):
    assert set(keys)<=rows.keys()
    values=[rows[k]['max_placed'] for k in keys]
    reach=[sum(v>=i for v in values) for i in (1,2,3,4)]
    delta=[mean(rows[s,p]['max_placed']-full[s,p]['max_placed'] for p in (0,2,3)) for s in scenes]
    r=random.Random(6280)
    sample=sorted(mean(r.choices(delta,k=32)) for _ in range(10_000))
    return dict(episodes=len(keys),mean=mean(values),reached=reach,
        two_to_three=reach[2]/reach[1] if reach[1] else None,
        ta_ratio=sum(rows[k]['agent_s'] for k in ta)/sum(ta.values()),
        vs_placement=mean(delta),ci95=[sample[250],sample[9750]])
schedule=root/'placement-ab-187730'
data={'placement_triggered':full,
      'fixed_63':load((root/'uniform900-187532').glob('*/p.*.json')),
      'fixed_47_both':load(p for j in range(3) for p in (schedule/str(j)).glob('p.*.json')),
      'probe_no_gradient':load(p for j in range(3,6) for p in (schedule/str(j)).glob('p.*.json'))}
labels=['base','alpha50','clip','candidate128','gradient47','gradient47_diversity','gradient47_memory']
for i,label in enumerate(labels):
    data[label]=load(p for j in range(i*3,i*3+3) for p in (out/str(j)).glob('p.*.json'))
    assert data[label].keys()==set(keys),label
references={'base':None,'alpha50':'base','clip':'alpha50','candidate128':'clip',
            'probe_no_gradient':'candidate128','gradient47':'probe_no_gradient',
            'gradient47_diversity':'gradient47','gradient47_memory':'gradient47',
            'fixed_47_both':'gradient47_diversity','fixed_63':'fixed_47_both',
            'placement_triggered':'fixed_47_both'}
def contrast(x,y):
    deltas=[mean(x[s,p]['max_placed']-y[s,p]['max_placed'] for p in (0,2,3)) for s in scenes]
    rng=random.Random(6280)
    draws=sorted(mean(rng.choices(deltas,k=32)) for _ in range(10_000))
    return dict(delta=mean(deltas),ci95=[draws[250],draws[9750]])
result={}
for name,ref in references.items():
    entry=stats(data[name])
    if ref:
        entry.update(reference=ref,paired=contrast(data[name],data[ref]))
    result[name]=entry
result['placement_triggered']['vs_fixed_63']=contrast(data['placement_triggered'],data['fixed_63'])
payload=json.dumps(dict(timing_pairs=len(ta),scenes=scenes,results=result),indent=2)
(out/'comparison.json').write_text(payload+'\n')
print(payload)
