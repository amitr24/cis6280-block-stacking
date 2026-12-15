import json, random, sys
from pathlib import Path
from statistics import mean

job=sys.argv[1]
root=Path('runs')
out=root/f'thirdbox900-{job}'
def load(paths):
    eps={}
    for path in paths:
        d=json.loads(path.read_text())
        assert d['task']==dict(target_count=4,horizon=1795,terminate_on_ground=False)
        assert d['sample_seed'] in (0,2,3) and d['split']=='val'
        assert (d['policy'],d['world_model'],d['goals'])==('p/policy.pt','w/model.pt','g/goals.npz')
        assert d['summary']['episodes']==len(d['episodes'])
        for e in d['episodes']:
            key=e['scene_seed'],d['sample_seed']
            assert key not in eps and 0<=e['max_placed']<=4 and e['agent_s']>0
            eps[key]=e
    return eps

paths=list(out.glob('*/p.*.json'))
assert len(paths)==33,len(paths)
cfg=json.loads(Path('official-dm-repo/experiments/official/config.json').read_text())
for f in paths:
    d=json.loads(f.read_text())
    assert d['config']==dict(cfg,reserve=16,wide=True)
    assert d['code']=='34f90ce059daceb3a4851074bcf5eb11e13607b3-dirty'
fixed=load(paths)
official=load((root/'official-dm-34f90ce').glob('*.json'))
assert len(fixed)==900 and fixed.keys()==official.keys()
research={}
ta={}
for s,p in fixed:
    previous=root/'plan3-trio900'/'episodes'/f'diverse_memory.s{s}.p{p}.json'
    research[s,p]=json.loads(previous.read_text())['episode']
    baseline=root/'plan3-adaptive-900'/'episodes'/f'baseline.s{s}.p{p}.json'
    if baseline.is_file():
        d=json.loads(baseline.read_text())
        assert d['hardware']['gpu']=='NVIDIA RTX A6000'
        ta[s,p]=d['episode']
scenes=sorted({s for s,p in fixed})
pairs=[(s,p) for s in scenes if all((s,k) in ta for k in (0,2,3)) for p in (0,2,3)]
assert len(scenes)==300 and len(pairs)==579
def stats(d):
    peak=[e['max_placed'] for e in d.values()]
    r=[sum(x>=i for x in peak) for i in range(1,5)]
    return dict(n=len(peak),mean=mean(peak),reached=r,agent_s=mean(e['agent_s'] for e in d.values()),
        ta_ratio=sum(d[k]['agent_s'] for k in pairs)/sum(ta[k]['agent_s'] for k in pairs),
        by_seed={p:mean(d[s,p]['max_placed'] for s in scenes) for p in (0,2,3)})
def compare(d):
    values=[mean(fixed[s,p]['max_placed']-d[s,p]['max_placed'] for p in (0,2,3)) for s in scenes]
    rng=random.Random(6280)
    samples=sorted(mean(rng.choices(values,k=len(values))) for _ in range(10_000))
    return dict(delta=mean(values),ci95=[samples[250],samples[9750]])
report=dict(fixed=stats(fixed),guard_official=stats(official),guard_research=stats(research),
            vs_official=compare(official),vs_research=compare(research),timing_pairs=len(pairs))
uniform_paths=list((root/'uniform900-187532').glob('*/p.*.json'))
if len(uniform_paths)==6:
    uniform=load(uniform_paths)
    assert uniform.keys()==fixed.keys()
    report.update(uniform=stats(uniform),vs_uniform=compare(uniform))
report['reserved_attempts']=sum(len(f.read_text().splitlines()) for f in out.glob('*/triggers-*.log'))
assert report['reserved_attempts'] <= 16*900
placement=load((root/'placement900-187564').glob('*/p.*.json'))
assert placement.keys()==fixed.keys()
report.update(placement=stats(placement),vs_placement=compare(placement))
report['expansions']=sum(len(f.read_text().splitlines()) for f in out.glob('*/wide-*.log'))
assert report['expansions']<=48*900
data=json.dumps(report,indent=2)
(out/'comparison.json').write_text(data+'\n')
print(data)
