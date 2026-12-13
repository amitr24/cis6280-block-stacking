"""Small readout of task state from the frozen world model's latent (the models stay frozen).

Trained on latents of live frames with simulator labels from development episodes
(diagnostics/label_rollouts.py). At test time it sees only latents of camera frames, goal images
and predicted futures. Course permission for a trained readout is NOT confirmed yet.
"""
import argparse
import glob
import hashlib
from pathlib import Path

import numpy as np
import torch

OUTPUTS = ('holding', 'count', 'box_dist_cm', 'height_cm', 'held_height_cm')


class Readout(torch.nn.Module):
    def __init__(self, dim=192, hidden=128):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(dim, hidden), torch.nn.GELU(), torch.nn.Dropout(.2),
                                       torch.nn.Linear(hidden, len(OUTPUTS)))
        for k, n in (('x_mean', dim), ('x_std', dim), ('y_mean', len(OUTPUTS)), ('y_std', len(OUTPUTS))):
            self.register_buffer(k, torch.zeros(n))

    def normalized(self, z):
        return self.net((z.float()-self.x_mean)/self.x_std)

    def forward(self, z):
        """Any leading shape -> dict of tensors; holding is a probability-like value in [0, 1]."""
        y = self.normalized(z)*self.y_std+self.y_mean
        out = {k: y[..., i] for i, k in enumerate(OUTPUTS)}
        out['holding'] = out['holding'].clamp(0, 1)
        out['count'] = out['count'].clamp(0, 4)
        out['box_dist_cm'] = out['box_dist_cm'].clamp_min(0)
        return out


def load(path, device, sha=None):
    data = Path(path).read_bytes()
    if sha and hashlib.sha256(data).hexdigest() != sha:
        raise ValueError('readout file does not match the configured hash')
    model = Readout()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.to(device).eval().requires_grad_(False)


def fit(z, y, steps=3000, seed=0):
    """Train on GPU when there is one; returns a CPU model in eval mode."""
    torch.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    z, y = torch.as_tensor(z, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
    ok = torch.isfinite(y)
    m = Readout(z.shape[1])
    m.x_mean, m.x_std = z.mean(0), z.std(0)+1e-6
    m.y_mean = torch.stack([y[ok[:, j], j].mean() for j in range(y.shape[1])])
    m.y_std = torch.stack([y[ok[:, j], j].std() for j in range(y.shape[1])])+1e-6
    t = torch.nan_to_num((y-m.y_mean)/m.y_std)
    # Rare three-box frames get more weight, so the count does not shrink toward one box.
    count = y[:, OUTPUTS.index('count')].round().long().clamp(0, 4)
    w = (1/torch.bincount(count, minlength=5).clamp_min(200).float()).sqrt()[count]
    m, z, t, w, ok = m.to(device), z.to(device), t.to(device), w.to(device), ok.to(device)
    opt = torch.optim.AdamW(m.net.parameters(), 1e-3, weight_decay=1e-2)
    for _ in range(steps):
        i = torch.multinomial(w, 512, replacement=True)
        loss = ((m.normalized(z[i])-t[i]).square()*ok[i]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m.cpu().eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('labels', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    files = [np.load(f) for f in sorted(glob.glob(str(a.labels/'s*.npz')))]
    keys = [str(k) for k in files[0]['keys']]
    z = np.concatenate([f['z'] for f in files])
    y = np.concatenate([f['y'] for f in files])[:, [keys.index(k) for k in OUTPUTS]]
    fold = np.concatenate([[i % 6]*len(f['z']) for i, f in enumerate(files)])
    pred = {k: np.zeros(len(z)) for k in OUTPUTS}
    for k in range(6):
        part = fit(z[fold != k], y[fold != k])
        with torch.no_grad():
            for n, v in part(torch.as_tensor(z[fold == k])).items():
                pred[n][fold == k] = v.numpy()
    c = y[:, 1].astype(int)
    r = pred['count'].round().astype(int)
    print('held-out scenes: count exact', (r == c).mean().round(3), 'per count', [(r[c == k] == k).mean().round(2) for k in range(4)])
    h = y[:, 0] == 1
    print('holding precision', h[pred['holding'] > .5].mean().round(3), 'recall', (pred['holding'][h] > .5).mean().round(3))
    ok = np.isfinite(y[:, 2])
    print('box distance MAE cm', np.abs(pred['box_dist_cm']-y[:, 2])[ok].mean().round(2))
    torch.save(fit(z, y).state_dict(), a.out)
    print('saved', a.out, hashlib.sha256(a.out.read_bytes()).hexdigest(), 'scenes', sorted(int(f['scene']) for f in files))


if __name__ == '__main__':
    main()
