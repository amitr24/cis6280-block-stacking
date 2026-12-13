"""Offline diagnostic only: how much of the latent distance is hand phase vs boxes placed?"""
import glob, json
from pathlib import Path
import imageio.v2 as iio, numpy as np, torch
from assignment.training.planning.agent import GoalPlanningAgent
B='/mnt/nlpgpu-io1/data/amitr24/cis6280/'
m=json.load(open(B+'runs/plan3-sample75/manifest.json')); f={k:v['path'] for k,v in m['files'].items()}
a=GoalPlanningAgent(f['policy'],'cuda',world_model=f['world_model'])
G=np.load(f['goals']); Z,C,P,S=[],[],[],[]
SF,SS,ST,SC=G['sub_frames'],G['sub_steps'],G['steps'],G['sub_count']
for i in range(300):
    z=a._encode(SF[i,:SC[i]]).cpu().numpy(); Z.append(z)
    for s in SS[i,:SC[i]]:
        t=ST[i]; t=t[t>=0]; k=int((t<=s).sum()); lo=t[k-1] if k else 0; hi=t[k] if k<len(t) else lo+400
        C.append(k); P.append((s-lo)/(hi-lo)); S.append(i)
Z=np.concatenate(Z); C,P,S=map(np.array,(C,P,S))
same_phase,adj,rand,same_box=[],[],[],[]
for i in range(300):
    ix=np.where((S==i)&(C<4))[0]; D=((Z[ix,None]-Z[None,ix])**2).sum(-1)
    for x in range(len(ix)):
        for y in range(x+1,len(ix)):
            dc=C[ix[y]]-C[ix[x]]; dp=abs(P[ix[y]]-P[ix[x]])
            if dc>=1 and dp<.08: same_phase.append(D[x,y])
            elif dc==0 and dp>.25: same_box.append(D[x,y])
print('squared latent distance, median')
print('  SAME hand phase, DIFFERENT boxes placed:',np.median(same_phase).round(1),len(same_phase))
print('  SAME boxes placed, DIFFERENT hand phase:',np.median(same_box).round(1),len(same_box))
gap=[((Z[j+1]-Z[j])**2).sum() for j in range(len(Z)-1) if S[j]==S[j+1]]; print('  consecutive subgoals:',np.median(gap).round(1),' advance threshold (x.25):',(np.median(gap)*.25).round(1))
def ridge(X,y,l=10.):
    mu,sd=X.mean(0),X.std(0)+1e-6; X=(X-mu)/sd; w=np.linalg.solve(X.T@X+l*np.eye(X.shape[1]),X.T@(y-y.mean())); return lambda Q:(Q-mu)/sd@w+y.mean()
tr,te=S<200,S>=200
h=ridge(Z[tr],C[tr].astype(float)); p=h(Z[te]); y=C[te]
print('linear box-count probe on held-out scenes: MAE',np.abs(p-y).mean().round(3),'exact',(np.round(p).clip(0,4)==y).mean().round(3),'r',np.corrcoef(p,y)[0,1].round(3))
var=lambda lab:sum(((Z[lab==k]-Z[lab==k].mean(0))**2).sum() for k in np.unique(lab))
T=((Z-Z.mean(0))**2).sum(); print('variance explained: box count',round(1-var(C)/T,3),' hand phase (5 bins)',round(1-var((P.clip(0,.999)*5).astype(int))/T,3),' scene',round(1-var(S)/T,3))
# transfer to live frames with true count
ok=[];err=[];lab=[];pr=[]; seen=set()
test_scenes=set(G['seeds'][200:].tolist()); train_all=ridge(Z,C.astype(float))
for q in sorted(glob.glob(B+'runs/plan3-regrasp-pilot/video/*.mp4')):
    r=json.load(open(q.replace('video','episodes').replace('.mp4','.json'))); n=Path(q).stem; i=G['seeds'].tolist().index(r['scene'])
    F=np.stack([x for x in iio.get_reader(q)])[:,:128]; z=torch.cat([a._encode(F[j:j+64]) for j in range(0,len(F),64)]).cpu().numpy()
    w=ridge(Z[S!=i],C[S!=i].astype(float)); p=w(z); st=r['episode']['stage_steps']
    peak=r['episode']['max_placed']
    y=np.array([sum(s<=5*t for s in st) for t in range(len(z))])
    if r['episode']['final_count']<peak: continue
    sm=np.array([p[max(0,t-19):t+1].mean() for t in range(len(p))]); lab+=list(y[20:]); pr+=list(sm[20:])
lab,pr=np.array(lab),np.array(pr); print('live frames (20-decision mean):',len(lab),'MAE',np.abs(lab-pr).mean().round(3),'exact',(np.round(pr).clip(0,4)==lab).mean().round(3),'r',np.corrcoef(lab,pr)[0,1].round(3))
for k in range(4): print('   true',k,'predicted mean',pr[lab==k].mean().round(2) if (lab==k).any() else None,(lab==k).sum())
