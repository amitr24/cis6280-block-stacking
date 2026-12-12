#!/bin/bash
#SBATCH --job-name=cis6280-research-validate
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
set -euo pipefail
B=/mnt/nlpgpu-io1/data/$USER/cis6280
export PLAN3_REPO="$B/plan3-research-repo" PLAN3_OUT="$B/runs/plan3-research-validate" PLAN3_PYTHON="$B/venv/bin/python"
cd "$PLAN3_REPO"
export PYTHONPATH=.
mkdir -p "$PLAN3_OUT"
"$PLAN3_PYTHON" - "$B/runs" "$PLAN3_OUT" <<'PY'
import json, sys
from pathlib import Path
root, out = map(Path, sys.argv[1:])
def read(path):
    return json.loads((root/path).read_text())
def write(name, value):
    (out/name).write_text(json.dumps(value, indent=2))

parent = read('plan3-research/manifest.json')
warm = read('plan3-research/summary.json')
eligible = []
for row in warm['results']:
    if row['name'] == 'alpha50_warm' and row['n'] == row['expected']:
        comp = row['comparisons']
        if (comp['baseline'].get('paired_scenes') == 12 and comp['baseline']['ratio'] <= 3
                and comp['alpha50_legacy']['delta'] > 0):
            eligible.append((comp['alpha50_legacy']['delta'], row['name']))
budget = root/'plan3-budget2-r1/recommendation.json'
if budget.exists():
    for row in json.loads(budget.read_text())['results']:
        comp = row['paired']
        if comp['baseline']['ratio'] <= 3 and comp['alpha50_legacy']['delta'] > 0:
            eligible.append((comp['alpha50_legacy']['delta'], row['name']))
winner = max(eligible)[1] if eligible else None
used = set(parent['excluded_scenes']) | set(parent['scenes'])
fresh = [s for s in read('plan3-scenes/confirm.json') if s not in used]
write('scenes.json', fresh[:12])
write('used.json', sorted(used))
write('selection.json', dict(eligible=eligible, selected=winner, source_manifest=parent['id']))
for key, value in parent['files'].items():
    write(key+'.json', value['path'])
PY
asset() { "$PLAN3_PYTHON" -c 'import sys,json; print(json.load(open(sys.argv[1])))' "$PLAN3_OUT/$1.json"; }
winner=$("$PLAN3_PYTHON" -c 'import sys,json; print(json.load(open(sys.argv[1]))["selected"] or "")' "$PLAN3_OUT/selection.json")
configs=(baseline alpha50_legacy)
if [[ -n "$winner" ]]; then configs+=("$winner"); fi
"$PLAN3_PYTHON" -m experiments.nlpgpu.plan3.run init --phase research \
  --policy "$(asset policy)" --world-model "$(asset world_model)" --goals "$(asset goals)" \
  --scenes "$PLAN3_OUT/scenes.json" --used-scenes "$PLAN3_OUT/used.json" \
  --configs "${configs[@]}" --shards 8 --gpu-name 'NVIDIA RTX A6000' --out "$PLAN3_OUT"
export PLAN3_MODE=work
W=$(sbatch --parsable --constraint=48GBgpu --array=0-7 --time=00:40:00 \
  --output="$B/logs/plan3-research-validation-%A_%a.out" experiments/nlpgpu/plan3/work.sbatch)
R=$(sbatch --parsable --dependency=afterany:$W --output="$B/logs/plan3-validation-report-%j.out" \
  --wrap="cd '$PLAN3_REPO' && '$PLAN3_PYTHON' -m experiments.nlpgpu.plan3.run report --out '$PLAN3_OUT'")
echo "validation workers=$W report=$R"
