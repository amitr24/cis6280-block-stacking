import json
import random
from statistics import mean
from pathlib import Path

root=Path('runs')
out=root/'lookahead-curve-187840'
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
pilot=load((root/'lookahead32-187708').glob('*/p.*.json'))
assert pilot.keys()==set(keys)
results={'placement_128_top2':stats(pilot)}
arms=[(n,2) for n in (16,32,64,192)] + [(128,k) for k in (4,8)]
for i,(candidates,width) in enumerate(arms):
    paths=[p for j in range(3*i,3*i+3) for p in (out/str(j)).glob('p.*.json')]
    assert len(paths)==3,(candidates,width)
    for p in paths:
        cfg=json.loads(p.read_text())['config']
        assert cfg['ahead'] and cfg['reserve']==16 and cfg['candidates']==candidates and cfg.get('width',2)==width
    rows=load(paths)
    assert rows.keys()==set(keys),(candidates,width)
    results[f'placement_{candidates}_top{width}']=stats(rows)
for entry in results.values():
    entry['within_compute_cap']=entry['ta_ratio']<=3
report=dict(planner='placement with subgoal lookahead',timing_pairs=len(ta),scenes=scenes,results=results)
data=json.dumps(report,indent=2)
(out/'comparison.json').write_text(data+'\n')
print(data)
