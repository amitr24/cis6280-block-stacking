#!/bin/bash
#SBATCH --job-name=cis6280-overnight
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
set -euo pipefail
B=/mnt/nlpgpu-io1/data/$USER/cis6280
export PLAN3_REPO="$B/plan3-placement-refine-repo" PLAN3_OUT="$B/runs/plan3-overnight" PLAN3_PYTHON="$B/venv/bin/python"
cd "$PLAN3_REPO"
export PYTHONPATH=.
mkdir -p "$PLAN3_OUT"
"$PLAN3_PYTHON" - "$B/runs" "$PLAN3_OUT" <<'PY'
import json, sys
from pathlib import Path
import numpy as np

root, out = map(Path, sys.argv[1:])
parent = json.loads((root/'plan3-reachable128/manifest.json').read_text())

def completed(name, n):
    path = root/name/'summary.json'
    if not path.exists():
        return {}
    manifest = json.loads((path.parent/'manifest.json').read_text())
    report = json.loads(path.read_text())
    if manifest['files'] != parent['files'] or report['manifest'] != manifest['id']:
        raise ValueError(f'{name} does not match the frozen assets')
    return {r['name']:r for r in report['results'] if r['n'] == n == r['expected']}

def eligible(row):
    return row and row['comparisons']['baseline'].get('ratio', float('inf')) <= 3

plain, grad = 'alpha50_c128', 'alpha50_grad_c128'
large = completed('plan3-alpha-grad75', 225)
screen = completed('plan3-placement-refine', 24)
prior = completed('plan3-alpha-refine', 24)
selected = plain
source = 'reachable128 plain c128 control'
grad_evidence = large if {grad, plain} <= large.keys() else prior
if {grad, plain} <= grad_evidence.keys() and eligible(grad_evidence[grad]) and grad_evidence[grad]['mean'] > grad_evidence[plain]['mean']:
    selected = grad
    source = '75-scene gradient comparison' if grad_evidence is large else 'completed eight-scene gradient comparison'
if {grad, plain} <= screen.keys():
    cutoff = max(screen[grad]['mean'], screen[plain]['mean'])
    additions = [n for n in ('alpha50_grad_release_c128', 'alpha50_grad_adaptive_c128')
                 if eligible(screen.get(n)) and screen[n]['mean'] > cutoff]
    if additions:
        selected = max(additions, key=lambda n: (screen[n]['mean'], -screen[n]['comparisons']['baseline']['ratio']))
        source = 'placement screen: positive paired mean against both c128 controls'
with np.load(parent['files']['goals']['path'], allow_pickle=False) as goals:
    scenes = sorted(map(int, goals['seeds']))
if len(scenes) != 300:
    raise ValueError('Expected all 300 frozen validation scenes')
(out/'scenes.json').write_text(json.dumps(scenes))
(out/'selection.json').write_text(json.dumps(dict(planner=selected, source=source, screen=screen, gradient_75=large), indent=2))
for key, value in parent['files'].items():
    (out/(key+'.json')).write_text(json.dumps(value['path']))
print('selected', selected, source, flush=True)
PY
asset() { "$PLAN3_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1])))' "$PLAN3_OUT/$1.json"; }
selected=$("$PLAN3_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["planner"])' "$PLAN3_OUT/selection.json")
"$PLAN3_PYTHON" -m experiments.nlpgpu.plan3.run init --phase overnight \
  --policy "$(asset policy)" --world-model "$(asset world_model)" --goals "$(asset goals)" \
  --scenes "$PLAN3_OUT/scenes.json" --configs baseline "$selected" \
  --shards 12 --gpu-name 'NVIDIA RTX A6000' --out "$PLAN3_OUT"
export PLAN3_MODE=work
W=$(sbatch --parsable --constraint=48GBgpu --array=0-11 --time=08:00:00 \
  --output="$B/logs/plan3-overnight-%A_%a.out" experiments/nlpgpu/plan3/work.sbatch)
R=$(sbatch --parsable --dependency=afterany:$W --time=00:05:00 --output="$B/logs/plan3-overnight-report-%j.out" \
  --wrap="cd '$PLAN3_REPO' && '$PLAN3_PYTHON' -m experiments.nlpgpu.plan3.run report --out '$PLAN3_OUT'")
echo "planner=$selected workers=$W report=$R"
