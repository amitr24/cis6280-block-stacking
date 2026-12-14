import csv, sys
from experiments.nlpgpu.plan3.study100 import ROOT, BASE, CONTROL, TA, SEEDS, read, save, stats
from experiments.nlpgpu.plan3.run import read_manifest, key, atomic, comparison, digest
out=ROOT/'plan3-final-ablation100'
comp=ROOT/'plan3-components100'
parent=read_manifest(comp,verify=True)
scenes=parent['scenes']
assert len(set(scenes))==100 and parent['seeds']==SEEDS
plain='alpha50_c128'
a=dict(candidates=16, generate=16,execute=1,tau=.25,mode='alpha',clip=False)
configs=dict(alpha16=a,alpha16_clip=dict(a,clip=True),alpha50_c128=dict(a,clip=True,candidates=128),
             probe128=dict(read_manifest(BASE)['configs'][CONTROL],refinement='alpha_score'))
out.mkdir(exist_ok=True)
for k in ['episodes','claims']: (out/k).mkdir(exist_ok=True)
m=save(out,parent,configs,scenes)
read_manifest(out,verify=True)
if sys.argv[1]=='prepare':
    for f in ['plan3-alpha-grad75','plan3-plain128-no-probe-train']:
        d=ROOT/f
        old=read_manifest(d)
        assert old['configs'][plain]==configs[plain]
        assert all(m[k]==old[k] for k in ('task','files','gpu','seeds'))
        assert all(old['sources'][k]==v for k,v in m['sources'].items() if k.endswith('/plan3/agent.py'))
        for s in scenes:
            if s not in old['scenes']: continue
            for p in SEEDS:
                j=(plain,s,p)
                r=read(d,old,j)
                if r and not read(out,m,j):
                    file=key(j)+'.json'
                    atomic(out/'episodes'/file,dict(r,manifest=m['id'],reuse=dict(manifest=old['id'],sha256=digest(d/'episodes'/file))))
                    assert read(out,m,j)
    print('reused',len(list((out/'episodes').glob('*.json'))))
    sys.exit()
dirs={'baseline':TA,**{n:out for n in configs},CONTROL:BASE,'diversity_only':comp,'memory_only':comp,'diverse_memory':ROOT/'plan3-trio900'}
rows,hw,records,results={ },set(),[],{}
for n,d in dirs.items():
    h=read_manifest(d)
    assert all(h[k]==m[k] for k in ('task','files','gpu','seeds'))
    rows[n]={}
    for s in scenes:
        for p in SEEDS:
            r=read(d,h,(n,s,p))
            assert r,(n,s,p)
            hw.add(tuple(r['hardware'][k] for k in ('gpu','driver','torch','cuda','python')))
            e=r['episode']
            rows[n][s,p]=e
            records.append([n,s,p,e['max_placed'],e['agent_s'],r.get('reuse',{}).get('manifest',h['id'])])
assert len(hw)==1,hw
prev='baseline'
for n,x in rows.items():
    ref={'memory_only':CONTROL,'diverse_memory':'diversity_only'}.get(n,prev)
    results[n]=dict(stats(x,rows[CONTROL],rows['baseline']),reference=ref,paired=comparison(x,rows[ref],SEEDS))
    prev=n
with (out/'results.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['planner','scene','seed','peak','agent_s','source'])
    w.writerows(records)
atomic(out/'report.json',dict(results=results,hardware=list(hw),scenes=scenes,seeds=SEEDS,configs={n:read_manifest(d)['configs'][n] for n,d in dirs.items()}))
