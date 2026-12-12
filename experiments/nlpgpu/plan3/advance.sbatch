#!/bin/bash
# CPU-only dependency job: advance only after every episode of the parent succeeds.
#SBATCH --job-name=cis6280-plan3-next
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
set -euo pipefail
: "${PLAN3_REPO:?}" "${PLAN3_OUT:?}" "${PLAN3_PYTHON:?}" "${PLAN3_BASE:?}"
cd "$PLAN3_REPO"
export PYTHONPATH="$PLAN3_REPO" OMP_NUM_THREADS=1
"$PLAN3_PYTHON" - <<'PY'
import json, os, subprocess, sys
from pathlib import Path
from experiments.nlpgpu.plan3.run import read_manifest, atomic
from experiments.nlpgpu.plan3.configs import CONTROLS

out, base = Path(os.environ['PLAN3_OUT']), Path(os.environ['PLAN3_BASE'])
repo, py = Path(os.environ['PLAN3_REPO']), sys.executable
m = read_manifest(out, verify=True)
def run(*args):
    subprocess.run([py, '-m', 'experiments.nlpgpu.plan3.run', *map(str, args)], check=True)
run('report', '--out', out)
summary = json.loads((out/'summary.json').read_text())['results']
if any(r['n'] != r['expected'] for r in summary):
    raise SystemExit('incomplete parent; do not select from missing pairs')
if m['phase'] == 'final':
    atomic(base/'runs'/'plan3-pipeline-complete.json', dict(manifest=m['id'], final=str(out)))
    print('PIPELINE COMPLETE', out, flush=True)
    raise SystemExit(0)

if m['phase'] == 'screen':
    run('promote', '--out', out)
    names = json.loads((out/'promoted.json').read_text())['configs']
    phase, scene_file = 'confirm', base/'runs/plan3-scenes/confirm.json'
    extra = ['--used-scenes', str(base/'runs/plan3-scenes/used_confirm.json')]
else:
    eligible = [r for r in summary if r['comparisons']['baseline'].get('ratio', 100) <= 3]
    # Preregistered empirical choice; winner intervals remain exploratory.
    eligible.sort(key=lambda r: (-r['comparisons']['baseline']['delta'],
                                r['comparisons']['baseline']['ratio'], r['name']))
    winner = eligible[0]['name'] if eligible else 'baseline'
    atomic(out/'selected.json', dict(manifest=m['id'], winner=winner,
                                     rule='largest paired gain within 3x; time/name tie breaks; exploratory'))
    names = list(dict.fromkeys([*CONTROLS, winner]))
    if m['phase'] == 'confirm':
        phase, scene_file = 'scaling', base/'runs/plan3-scenes/confirm.json'
        extra = ['--scale-method', winner]
    else:
        phase, scene_file = 'final', base/'runs/plan3-scenes/final.json'
        import numpy as np
        with np.load(m['files']['goals']['path']) as g:
            atomic(scene_file, sorted(int(s) for s in g['seeds']))
        extra = []

next_out = base/'runs'/('plan3-'+phase+'-r1')
args = ['init', '--phase', phase, '--out', str(next_out), '--parent-out', str(out),
        '--scenes', str(scene_file), '--shards', str(m['shards']), '--gpu-name', m['gpu'],
        '--configs', *names, *extra]
for k, option in [('policy', '--policy'), ('world_model', '--world-model'), ('goals', '--goals')]:
    args += [option, m['files'][k]['path']]
run(*args)
env = dict(os.environ, PLAN3_OUT=str(next_out))
def submit(script, *flags, **changes):
    e = dict(env, **changes)
    return subprocess.check_output(['sbatch', '--parsable', *flags, str(repo/'experiments/nlpgpu/plan3'/script)], env=e, text=True).strip().split(';')[0]
smoke = submit('work.sbatch', '--constraint=48GBgpu', '--time=02:00:00',
               f'--output={base}/logs/plan3-{phase}-smoke-%j.out', PLAN3_MODE='smoke')
workers = submit('work.sbatch', '--constraint=48GBgpu', f'--array=0-{m["shards"]-1}',
                 f'--dependency=afterok:{smoke}', '--kill-on-invalid-dep=yes',
                 f'--output={base}/logs/plan3-{phase}-%A_%a.out', PLAN3_MODE='work')
advance = submit('advance.sbatch', f'--dependency=afterok:{workers}', '--kill-on-invalid-dep=yes',
                 f'--output={base}/logs/plan3-{phase}-advance-%j.out')
atomic(out/'next_stage.json', dict(parent=m['id'], phase=phase, out=str(next_out),
                                  smoke=smoke, workers=workers, advance=advance))
print('NEXT STAGE', phase, smoke, workers, advance, flush=True)
PY
