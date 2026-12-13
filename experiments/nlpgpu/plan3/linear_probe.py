"""Ridge probes on frozen latents; offline labels never enter the online agent."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
from .agent import ScoringAgent

class LinearProbe(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        for k,v in state.items(): self.register_buffer(k,v)
    def forward(self,z):
        return (((z.float()-self.mean)/self.std)@self.weight+self.bias).clamp_min(0)

def fit(z,y):
    mean=z.mean(0); std=z.std(0).clip(1e-6); x=(z-mean)/std; bias=y.mean(0)
    w=np.linalg.solve(x.T@x+100*np.eye(x.shape[1]),x.T@(y-bias))
    return {k:torch.tensor(v,dtype=torch.float32) for k,v in dict(mean=mean,std=std,weight=w,bias=bias).items()}

def metrics(p,y):
    p=np.asarray(p); y=np.asarray(y); h=p[:,0]>.5; t=y[:,0]>.5
    return dict(n=len(y),holding_precision=float((h&t).sum()/max(h.sum(),1)),
                holding_recall=float((h&t).sum()/max(t.sum(),1)),
                count_mae=float(abs(p[:,1]-y[:,1]).mean()),
                count_accuracy=float((p[:,1].round().clip(0,4)==y[:,1]).mean()))

class ProbeAgent(ScoringAgent):
    def __init__(self,*a,probe=None,**kw):
        super().__init__(*a,**kw)
        self.probe=LinearProbe(torch.load(Path(__file__).parent/probe,weights_only=True)).to(self.device).eval()
    def adjust_score(self,score,pred):
        current=self.probe(self.frames[-1]); future=self.probe(pred)
        count=current[1].clamp(0,4); holding=current[0].clamp(0,1)
        gained=(future[:,-4:,1].mean(1).clamp(0,4)-count).clamp(0,1)
        lost=(count-future[:,-4:,1].mean(1).clamp(0,4)).clamp(0,1)
        grasp=future[:,:8,0].clamp(0,1).mean(1)
        # Primary-score band prevents a probe from choosing a bad goal trajectory.
        spread=torch.quantile(score,.75)-torch.quantile(score,.25)
        eligible=score<=score.min()+.1*spread
        utility=gained-lost+(1-holding)*.25*grasp-holding*.25*(1-grasp)*(1-gained)
        return (-utility).masked_fill(~eligible,float('inf'))

def main():
    p=argparse.ArgumentParser(); p.add_argument('labels',type=Path);p.add_argument('manifest',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    excluded=set(json.loads(a.manifest.read_text())['scenes'])
    rows=[]
    for path in sorted(a.labels.glob('s*.npz')):
        with np.load(path) as f:
            if int(f['scene']) in excluded: continue
            keys=list(f['keys']); y=f['y'][:,[keys.index('holding'),keys.index('count')]]
            rows.append((int(f['scene']),f['z'].copy(),y.copy(),f['pred'].copy(),hashlib.sha256(path.read_bytes()).hexdigest()))
    assert len(rows)>=6, 'need >=6 training/validation scenes'
    valid=rows[::5]; train=[r for r in rows if r[0] not in {v[0] for v in valid}]
    model=LinearProbe(fit(np.concatenate([r[1] for r in train]),np.concatenate([r[2] for r in train])))
    with torch.no_grad():
        real=np.concatenate([model(torch.tensor(r[1])).numpy() for r in valid])
        predicted=np.concatenate([model(torch.tensor(r[3][:-1])).numpy() for r in valid])
    report=dict(train_scenes=[r[0] for r in train],validation_scenes=[r[0] for r in valid],excluded_scenes=sorted(excluded),
                real=metrics(real,np.concatenate([r[2] for r in valid])),
                predicted_one_step=metrics(predicted,np.concatenate([r[2][1:] for r in valid])),
                label_hashes={str(r[0]):r[4] for r in rows})
    # Freeze this model; do not refit on the validation scenes.
    torch.save(model.state_dict(),a.out)
    report['sha256']=hashlib.sha256(a.out.read_bytes()).hexdigest()
    a.out.with_suffix('.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
