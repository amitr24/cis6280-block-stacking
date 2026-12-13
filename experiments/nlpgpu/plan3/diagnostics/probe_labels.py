"""Which true quantities can be read from the frozen latent? 6-fold cross-validation BY SCENE."""
import glob
import json
import sys

import numpy as np
import torch

D = [np.load(p) for p in sorted(glob.glob(sys.argv[1]+'/s*.npz'))]
keys = [str(k) for k in D[0]['keys']]
Z = np.concatenate([d['z'] for d in D]).astype(np.float64)
Y = np.concatenate([d['y'] for d in D])
S = np.concatenate([[i]*len(d['z']) for i, d in enumerate(D)])
T = np.concatenate([np.arange(len(d['z'])) for d in D])/359.
fold = S % 6
print(len(D), 'episodes', len(Z), 'frames')


def ridge(X, y, Q, l=30.):
    mu, sd = X.mean(0), X.std(0)+1e-6
    X, Q = (X-mu)/sd, (Q-mu)/sd
    return Q@np.linalg.solve(X.T@X+l*np.eye(X.shape[1]), X.T@(y-y.mean()))+y.mean()


def mlp(X, y, Q):
    torch.manual_seed(0)
    mu, sd, m, s = X.mean(0), X.std(0)+1e-6, y.mean(), y.std()+1e-6
    X, Q, t = (torch.tensor(v, dtype=torch.float32) for v in ((X-mu)/sd, (Q-mu)/sd, (y-m)/s))
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 128), torch.nn.GELU(), torch.nn.Dropout(.2), torch.nn.Linear(128, 1))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    for _ in range(1500):
        i = torch.randint(len(X), (512,))
        loss = (net(X[i])[:, 0]-t[i]).square().mean()
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return net(Q)[:, 0].double().numpy()*s+m


def cv(fit, X, y, ok):
    p = np.full(len(y), np.nan)
    for k in range(6):
        tr, te = ok & (fold != k), ok & (fold == k)
        p[te] = fit(X[tr], y[tr], X[te])
    return p


def auc(y, p):
    r = np.empty(len(p)); r[np.argsort(p)] = np.arange(1, len(p)+1)
    n = y.sum()
    return (r[y == 1].sum()-n*(n+1)/2)/(n*(len(y)-n))


def r2(y, p):
    return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()


out = {}
time = np.stack([T, T**2, T**3], 1)
for j, k in enumerate(keys):
    y, ok = Y[:, j], np.isfinite(Y[:, j])
    if k in ('height_cm',):
        print(f'{k}: only frames with count>=1 in the second line')
    pl, pm, pt = cv(ridge, Z, y, ok), cv(mlp, Z, y, ok), cv(ridge, time, y, ok)
    out[k] = (pl, pm)
    if k in ('holding', 'touching'):
        b = lambda p: (np.mean(p[ok & (y == 1)] > .5)+np.mean(p[ok & (y == 0)] <= .5))/2
        print(f'{k:16s} positive {y.mean():.2f} | AUC linear {auc(y, pl):.3f} mlp {auc(y, pm):.3f} time-only {auc(y, pt):.3f} | balanced acc linear {b(pl):.3f} mlp {b(pm):.3f}')
    else:
        f = lambda p, q=ok: f'R2 {r2(y[q], p[q]):.2f} MAE {np.abs(y[q]-p[q]).mean():.2f}'
        print(f'{k:16s} sd {y[ok].std():.2f} | linear {f(pl)} | mlp {f(pm)} | time-only {f(pt)}')
        if k == 'height_cm':
            q = Y[:, keys.index('count')] >= 1
            print(f'   count>=1: linear {f(pl, q)} | mlp {f(pm, q)} | time-only {f(pt, q)}')
c, h = Y[:, keys.index('count')].astype(int), Y[:, keys.index('holding')]
for n, p in zip(('linear', 'mlp'), out['count']):
    r = np.round(p).clip(0, 4).astype(int)
    print('count', n, 'exact', np.mean(r == c).round(3), 'always-most-common', np.mean(c == np.bincount(c).argmax()).round(3),
          'balanced', np.mean([np.mean(r[c == k] == k) for k in range(4) if (c == k).any()]).round(3))
    for k in range(5):
        if (c == k).any():
            print('   true', k, 'n', (c == k).sum(), 'scenes', len(set(S[c == k])), 'predicted', np.bincount(r[c == k], minlength=5))
# averaging the count over 20 decisions, as a stall detector would
p = out['count'][1]
sm = np.concatenate([[p[S == s][max(0, t-19):t+1].mean() for t in range((S == s).sum())] for s in range(len(D))])
cs = np.concatenate([[len(set(c[S == s][max(0, t-19):t+1])) == 1 for t in range((S == s).sum())] for s in range(len(D))])
print('count mlp, 20-decision mean, frames where count was steady: exact', np.mean(np.round(sm[cs]) == c[cs]).round(3))
hp = out['holding'][1]
print('holding mlp: precision', np.mean(h[hp > .5]).round(3), 'recall', np.mean(hp[h == 1] > .5).round(3))
# does the readout survive one-step prediction by the world model?
P = np.concatenate([d['pred'] for d in D]).astype(np.float64)
nxt = np.flatnonzero(S[:-1] == S[1:])
for k in ('holding', 'count'):
    y = Y[:, keys.index(k)]; q = np.zeros(len(nxt))
    for f in range(6):
        te = fold[nxt] == f
        q[te] = ridge(Z[fold != f], y[fold != f], P[nxt[te]])
    print('from 1-step PREDICTED latent:', k, f'AUC {auc(y[nxt+1], q):.3f}' if k == 'holding' else f'R2 {r2(y[nxt+1], q):.2f}')
