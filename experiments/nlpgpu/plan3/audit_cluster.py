"""Read archived JSON reports and locate existing frozen release artifacts. No generation."""
import argparse
import json
from pathlib import Path
from .run import atomic, digest
from assignment.training.data.signals import scene_split


def collect(obj, used):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ('scene', 'scene_seed') and type(v) is int:
                used.add(v)
            elif k in ('seeds', 'scene_seeds') and isinstance(v, list):
                used.update(s for s in v if type(s) is int)
            collect(v, used)
    elif isinstance(obj, list):
        for v in obj:
            collect(v, used)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    used, reports, errors = set(), [], []
    for f in sorted((a.base/'runs').rglob('*.json')):
        # Explicitly exclude this round's outputs if an audit is rerun.
        if any(part.startswith('plan3') for part in f.relative_to(a.base/'runs').parts):
            continue
        try:
            obj = json.loads(f.read_text())
            collect(obj, used)
            reports.append(dict(path=str(f), sha256=digest(f)))
        except (ValueError, OSError) as e:
            errors.append(dict(path=str(f), error=str(e)))
    if errors:
        raise ValueError(f'unreadable prior reports; audit before selecting fresh scenes: {errors}')
    # Conservative documented exposures even when old raw reports are absent.
    val, seed = [], 100000
    while len(val) < 100:
        if scene_split(seed) == 'val':
            val.append(seed)
        seed += 1
    used.update(val)
    used.update([100085, 100558, 102725, 100035, 100038, 100069, 100258, 100492,
                 100967, 101260, 101573, 101647, 102085])
    used.update(s for s in range(103242, 103818) if scene_split(s) == 'val')
    matches = {}
    for key, suffix in dict(policy='policy/df-smwm-c1-sigma04/policy.pt',
                            world_model='jepa/smwm-c3/model.pt',
                            goals='goals/scripted-val300-every80/goals.npz').items():
        paths = sorted((a.base/'hf_cache').glob('**/snapshots/*/'+suffix))
        if not paths:
            raise FileNotFoundError(f'no EXISTING release artifact {suffix}; do not generate goals')
        artifacts = [dict(path=str(f.resolve()), sha256=digest(f)) for f in paths]
        if len({f['sha256'] for f in artifacts}) != 1:
            raise ValueError(f'multiple differing frozen artifacts for {key}; resolve explicitly')
        matches[key] = dict(path=str(paths[0]), sha256=artifacts[0]['sha256'])
    atomic(a.out/'used_prior.json', sorted(used))
    atomic(a.out/'audit.json', dict(reports=reports, frozen=matches,
                                   declared_exposures='EXPERIMENTS first 100; handoff entries 1-3; archived JSON',
                                   used_scenes=len(used)))
    print(json.dumps(dict(frozen=matches, used_scenes=len(used), prior_reports=len(reports)), indent=2))


if __name__ == '__main__':
    main()
