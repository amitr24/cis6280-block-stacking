#!/bin/bash
#SBATCH --job-name=cis6280-budget-report
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
set -euo pipefail
cd "${PLAN3_REPO:?}"
export PYTHONPATH="$PLAN3_REPO"
"${PLAN3_PYTHON:?}" -m experiments.nlpgpu.plan3.run report --out "${PLAN3_OUT:?}"
"$PLAN3_PYTHON" - <<'PY'
import json
import os
from pathlib import Path
from experiments.nlpgpu.plan3.run import atomic, comparison, key, read_manifest, valid_record

pilot = Path(os.environ['PLAN3_PILOT'])
budget = Path(os.environ['PLAN3_OUT'])
m = read_manifest(budget, verify=True)
p = read_manifest(pilot)
if (m['parent'], m['scenes'], m['seeds'], m['files'], m['gpu'], m['task']) != (
    p['id'], p['scenes'], p['seeds'], p['files'], p['gpu'], p['task']
):
    raise SystemExit('Pilot and budget manifests are incompatible')

software = set()
def rows(directory, manifest, name):
    records = {}
    for scene in manifest['scenes']:
        for seed in manifest['seeds']:
            job = name, scene, seed
            path = directory/'episodes'/(key(job)+'.json')
            if not valid_record(path, manifest, job):
                raise SystemExit(f'Missing paired record {path}')
            record = json.loads(path.read_text())
            h = record['hardware']
            software.add(tuple(h[k] for k in ('gpu', 'torch', 'cuda', 'python', 'driver')))
            records[scene, seed] = record['episode']
    return records

controls = {n: rows(pilot, p, n) for n in ('baseline', 'alpha50_legacy')}
results = []
for name in m['configs']:
    candidate = rows(budget, m, name)
    paired = {n: comparison(candidate, r) for n, r in controls.items()}
    results.append(dict(name=name,
                        mean_boxes=sum(r['max_placed'] for r in candidate.values())/len(candidate),
                        paired=paired))
if len(software) != 1:
    raise SystemExit('Pilot and budget used different hardware or software')
eligible = [r for r in results if r['paired']['baseline']['ratio'] <= 3
            and r['paired']['alpha50_legacy']['delta'] > 0]
eligible.sort(key=lambda r: (-r['paired']['alpha50_legacy']['delta'],
                             r['paired']['baseline']['ratio'], r['name']))
decision = dict(manifest=m['id'], pilot=p['id'], results=results,
                recommended_planner=eligible[0]['name'] if eligible else 'alpha50_legacy',
                rule='Positive paired gain over alpha50 within 3x. Confirm on fresh scenes before choosing a finalist.')
atomic(budget/'recommendation.json', decision)
print(json.dumps(decision, indent=2))
PY
