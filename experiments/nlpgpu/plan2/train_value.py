"""Train the progress scorer (value.py) on the released dataset's latents, then check it.

  python train_value.py --index index.json --latents latents.f16 --world-model model.pt --out DIR [--onpolicy train-*.npz]

Train/val are the dataset's own scene splits; no benchmark or tuning scene is in the dataset (seeds 400000-419999).
Labels: final box count per run, and blocks left for runs that completed the stack.
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from assignment.training.planning.value import BIN, BINS, SIGMA, Value


def frames(index, split):
    """Per usable frame: row in the latent file, blocks elapsed, sigma, final count, blocks to go (-1 = never completed)."""
    out = []
    for e in index['episodes']:
        if e['split'] != split:
            continue
        n = min(e['control_steps']//5, e['length']-1)+1
        t = np.arange(n)
        togo = (n-1-t) if e['outcome'] == 'full_stack' else np.full(n, -1)
        out.append(np.stack([e['start']+t, t, np.full(n, (e['sigma'] or 0)*1e6), np.full(n, min(e['placed'], 4)), togo]))
    return np.concatenate(out, 1).astype(np.int64)


def rank_corr(a, b):
    """Spearman along the last axis."""
    r = [x.argsort(-1).argsort(-1).float() for x in (a, b)]
    r = [x-x.mean(-1, keepdim=True) for x in r]
    return (r[0]*r[1]).sum(-1)/(r[0].square().sum(-1)*r[1].square().sum(-1)).sqrt().clamp_min(1e-9)


def auc(score, y):
    r = score.argsort().argsort().double()+1
    p, n = y.sum().double(), (~y).sum().double()
    return float((r[y].sum()-p*(p+1)/2)/(p*n)) if p and n else float('nan')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--index', required=True); p.add_argument('--latents', required=True)
    p.add_argument('--world-model', required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--onpolicy', nargs='*', default=[])
    p.add_argument('--steps', type=int, default=12000); p.add_argument('--batch', type=int, default=8192)
    p.add_argument('--eval-every', type=int, default=500)
    a = p.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    index = json.loads(Path(a.index).read_text())
    dim = Path(a.latents).stat().st_size//2//index['frames']
    z = torch.from_numpy(np.fromfile(a.latents, np.float16).reshape(index['frames'], dim)).to(dev)
    tr, va = (torch.from_numpy(frames(index, s)).to(dev) for s in ('train', 'val'))
    print(f'latents {tuple(z.shape)}; train frames {tr.shape[1]:,}, val frames {va.shape[1]:,}', flush=True)
    net = Value(dim).to(dev)
    s = z[tr[0, torch.randint(tr.shape[1], (200000,), device=dev)]].float()
    net.mean.copy_(s.mean(0)); net.std.copy_(s.std(0).clamp_min(1e-4))
    done = [(d[4] >= 0).nonzero()[:, 0] for d in (tr, va)]

    def batch(d, idx, noise):
        row, t, sig, cnt, togo = d[:, idx]
        x = net.norm(z[row])
        if noise:
            x = x+.1*torch.randn_like(x)
        return x, t.float(), sig.float()/1e6, cnt, (togo//BIN).clamp(max=BINS-1), togo >= 0

    def losses(d, idx, noise):
        x, t, sig, cnt, b, ok = batch(d, idx, noise)
        c, g = net.logits(x, t, sig)
        lc = torch.stack([F.cross_entropy(k, cnt) for k in c])
        lg = torch.stack([F.cross_entropy(k[ok], b[ok]) for k in g]) if ok.any() else torch.zeros(len(g), device=dev)
        return lc, lg

    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps, pct_start=.05)
    vi = torch.randint(va.shape[1], (min(60000, va.shape[1]),), device=dev)
    vg = done[1][torch.randint(len(done[1]), (min(60000, len(done[1])),), device=dev)]
    best = {}
    for step in range(1, a.steps+1):
        net.train()
        # a quarter of each batch from completed runs, the only ones with a blocks-to-go label
        idx = torch.cat([torch.randint(tr.shape[1], (a.batch*3//4,), device=dev),
                         done[0][torch.randint(len(done[0]), (a.batch//4,), device=dev)]])
        x, t, sig, cnt, b, ok = batch(tr, idx, True)
        c, g = net.logits(x, t, sig)
        n = a.batch*3//4                       # count head: only the unbiased part of the batch
        loss = sum(F.cross_entropy(k[:n], cnt[:n]) for k in c)+sum(F.cross_entropy(k[ok], b[ok]) for k in g)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            net.eval()
            with torch.no_grad():
                lc, lg = losses(va, vi, False)[0].mean().item(), losses(va, vg, False)[1].mean().item()
            for name, l in (('count', lc), ('ttg', lg)):      # each head keeps its own best step
                if l < best.get(name, (9e9,))[0]:
                    best[name] = (l, step, {k: v.detach().clone() for k, v in getattr(net, name).state_dict().items()})
            print(f'step {step:6d} train {loss.item()/8:.3f} val count {lc:.3f} ttg {lg:.3f}', flush=True)
    for name in ('count', 'ttg'):
        getattr(net, name).load_state_dict(best[name][2])
    net.eval()
    a.out.mkdir(parents=True, exist_ok=True)
    rep = dict(best={k: v[:2] for k, v in best.items()})

    # --- check 1: held-out scenes of the dataset, low-noise runs only
    with torch.no_grad():
        low = va[:, va[2] <= .04*1e6]
        rows = []
        for t in (60, 120, 180, 240, 300):
            d = low[:, low[1] == t]
            if d.shape[1] < 20:
                continue
            pred = net(z[d[0]].float(), d[1])[0].mean(0)
            rows.append(dict(block=t, runs=d.shape[1], auc_ge2=auc(pred, d[3] >= 2), auc_ge3=auc(pred, d[3] >= 3)))
        d = va[:, vg]
        g = torch.cat([net(z[r].float(), torch.zeros(len(r), device=dev))[1].mean(0) for r in d[0].split(20000)])
        rep['count'] = rows
        rep['ttg'] = dict(mean_abs_error_blocks=float((g-d[4]).abs().mean()),
                          predicting_the_average=float((d[4]-d[4].float().mean()).abs().mean()))

        # --- check 2: the official policy's own candidate plans. Does scoring the world model's prediction
        # agree with scoring what really happened in the simulator? 1 = same order, 0 = unrelated.
        if a.onpolicy:
            from assignment.training.training.jepa import load_model
            wm = load_model(a.world_model, dev)[0]
            R = dict(count=[], ttg=[]); S = dict(count=[], ttg=[]); E = dict(count=[], ttg=[]); pick = dict(count=[], ttg=[])
            for f in a.onpolicy:
                with np.load(f) as q:
                    q = {k: q[k] for k in ('step', 'past', 'chunks', 'ctx', 'tgt')}
                for i in range(len(q['step'])):
                    past, ch, cx, tg = (torch.from_numpy(q[k][i].astype(np.float32)).to(dev) for k in ('past', 'chunks', 'ctx', 'tgt'))
                    k = len(ch)
                    pred = wm.rollout(cx[None].expand(k, -1, -1), wm.action_encoder(torch.cat([past[None].expand(k, -1, -1), ch], 1)), ch.shape[1])
                    t = (int(q['step'][i])//5+torch.arange(ch.shape[1]-3, ch.shape[1]+1, device=dev)).expand(k, 4)
                    P, T = net(pred[:, -4:].float(), t), net(tg[:, -4:], t)
                    for j, name in enumerate(('count', 'ttg')):
                        pp, tt = P[j].mean(-1), T[j].mean(-1)                 # (ensemble, candidates)
                        R[name].append(float(rank_corr(pp.mean(0), tt.mean(0))))
                        S[name].append(float(tt.mean(0).std())); E[name].append(float((tt-tt.mean(1, keepdim=True)).std(0).mean()))
                        best_i = pp.mean(0).argmax() if name == 'count' else pp.mean(0).argmin()
                        gain = tt.mean(0)[best_i]-tt.mean(0).mean()
                        pick[name].append(float(gain if name == 'count' else -gain))
            rep['candidates'] = {n: dict(states=len(R[n]), rank_agreement=np.mean(R[n]), spread_between_candidates=np.mean(S[n]),
                                         ensemble_disagreement=np.mean(E[n]), gain_of_pick_over_average=np.mean(pick[n])) for n in R}
    finite = all(torch.isfinite(v).all() for v in net.state_dict().values())
    print('VALUE REPORT', json.dumps(rep, indent=1), flush=True)
    if not finite:
        raise SystemExit('scorer has non-finite weights')
    (a.out/'report.json').write_text(json.dumps(rep, indent=1))
    tmp = a.out/'value.tmp'
    torch.save(dict(args=net.args, state=net.state_dict()), tmp); tmp.replace(a.out/'value.pt')
    print('VALUE DONE', a.out/'value.pt', flush=True)


if __name__ == '__main__':
    main()
