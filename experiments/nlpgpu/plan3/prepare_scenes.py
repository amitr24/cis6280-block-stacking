"""Pick 20+50 unused scenes exclusively from an existing frozen goals file.

Prior reports are evidence, not an exhaustive inventory: --used-scenes is REQUIRED and
must include all known earlier exposures, including screens and any runs not archived here.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from .run import atomic, digest, integers


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--goals', type=Path, required=True)
    p.add_argument('--used-scenes', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    used = set(integers(a.used_scenes))
    with np.load(a.goals, allow_pickle=False) as goals:
        available = sorted(set(int(s) for s in goals['seeds'])-used)
    if len(available) < 70:
        raise ValueError(f'only {len(available)} unused scenes in frozen file; need 70; no goals generation allowed')
    chosen = np.random.default_rng(20261212).choice(available, 70, replace=False).tolist()
    for name, scenes in dict(screen=chosen[:20], confirm=chosen[20:],
                              used_screen=sorted(used), used_confirm=sorted(used | set(chosen[:20]))).items():
        path = a.out/(name+'.json')
        if path.exists() and json.loads(path.read_text()) != scenes:
            raise ValueError('scene selection changed; choose a new output path')
        atomic(path, scenes)
    atomic(a.out/'selection.json', dict(goals_sha256=digest(a.goals), used_sha256=digest(a.used_scenes),
                                       draw_seed=20261212, available=len(available), screen=chosen[:20], confirm=chosen[20:]))


if __name__ == '__main__':
    main()
