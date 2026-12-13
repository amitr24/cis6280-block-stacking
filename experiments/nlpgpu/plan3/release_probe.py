"""Fit a linear release-readiness proxy from archived frozen latents."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .linear_probe import LinearProbe


def examples(path):
    with np.load(path) as data:
        keys = data['keys'].tolist()
        y = {key: data['y'][:, keys.index(key)] for key in
             ('holding', 'hand_x_cm', 'hand_y_cm', 'held_height_cm', 'height_cm')}
        # Archived hand position is an offline proxy for held-box position.
        # The nominal task goal is (16, 0) cm, and its half-width is 8.5 cm.
        near = np.maximum(abs(y['hand_x_cm'] - 16), abs(y['hand_y_cm'])) < 6.5
        lifted_above_stack = y['held_height_cm'] >= y['height_cm'] + 1
        return data['z'], data['pred'], y['holding'] > .5, near & lifted_above_stack


def fit(z, y):
    prior = y.mean()
    if not .05 < prior < .95:
        raise ValueError('Insufficient examples of both release-readiness classes')
    mean = z.mean(0)
    std = z.std(0).clip(1e-6)
    x = np.column_stack(((z - mean) / std, np.ones(len(z))))
    weights = np.where(y, .5 / prior, .5 / (1 - prior))
    ridge = 100 * np.eye(x.shape[1]); ridge[-1, -1] = 0
    coef = np.linalg.solve(x.T @ (weights[:, None] * x) + ridge, x.T @ (weights * y))
    return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in
            dict(mean=mean, std=std, weight=coef[:-1, None], bias=coef[-1:]).items()}


def validate(model, paths, predicted=False):
    observed, labels = [], []
    for path in paths:
        z, pred, holding, ready = examples(path)
        if predicted:
            z, holding, ready = pred[:-1], holding[1:], ready[1:]
        observed.extend(model(torch.as_tensor(z[holding])).flatten().tolist())
        labels.extend(ready[holding].tolist())
    label = np.array(labels, dtype=bool)
    if not label.any() or label.all():
        raise ValueError('Both validation classes must be present')
    positive = np.array(observed) >= .5
    return dict(n=len(label), positive=int(label.sum()), recall=float(positive[label].mean()),
                specificity=float((~positive[~label]).mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('labels', type=Path)
    p.add_argument('split', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    split = json.loads(a.split.read_text())
    train = [a.labels/f's{scene}.npz' for scene in split['train_scenes']]
    valid = [a.labels/f's{scene}.npz' for scene in split['validation_scenes']]
    z, labels = [], []
    for path in train:
        real, _, holding, ready = examples(path)
        z.append(real[holding]); labels.append(ready[holding])
    model = LinearProbe(fit(np.concatenate(z), np.concatenate(labels))).eval()
    torch.save(model.state_dict(), a.output)
    report = dict(real=validate(model, valid), one_step=validate(model, valid, predicted=True),
                  train_scenes=split['train_scenes'], validation_scenes=split['validation_scenes'],
                  sha256=hashlib.sha256(a.output.read_bytes()).hexdigest())
    a.output.with_suffix('.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ('real', 'one_step', 'sha256')}), flush=True)


if __name__ == '__main__':
    main()
