#!/bin/bash
#SBATCH --job-name=cis6280-stallfix-fast
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
# Deadline screen: eight matched scenes, 24 episodes per arm.
set -euo pipefail
B=/mnt/nlpgpu-io1/data/$USER/cis6280
export PLAN3_REPO="$B/plan3-stallfix128-fast-repo" PLAN3_OUT="$B/runs/plan3-stallfix128-fast" PLAN3_PYTHON="$B/venv/bin/python"
cd "$PLAN3_REPO"
export PYTHONPATH=.
mkdir -p "$PLAN3_OUT"
"$PLAN3_PYTHON" - "$B/runs" "$PLAN3_OUT" <<'PY'
import json, random, sys
from pathlib import Path
root, out = map(Path, sys.argv[1:])
parent = json.loads((root/'plan3-stallfix128/manifest.json').read_text())
if len(parent['scenes']) != 75 or parent['seeds'] != [0, 2, 3]:
    raise ValueError('Expected 75 quarter-benchmark scenes and three seeds')
draw_seed = 6280129
(out/'scenes.json').write_text(json.dumps(sorted(random.Random(draw_seed).sample(parent['scenes'], 8))))
(out/'draw.json').write_text(json.dumps(dict(seed=draw_seed, source_manifest=parent['id'])))
(out/'used.json').write_text(json.dumps(parent['excluded_scenes']))
for k, v in parent['files'].items():
    (out/(k+'.json')).write_text(json.dumps(v['path']))
PY
asset() { "$PLAN3_PYTHON" -c 'import sys,json; print(json.load(open(sys.argv[1])))' "$PLAN3_OUT/$1.json"; }
"$PLAN3_PYTHON" -m experiments.nlpgpu.plan3.run init --phase stall_fixes \
  --policy "$(asset policy)" --world-model "$(asset world_model)" --goals "$(asset goals)" \
  --scenes "$PLAN3_OUT/scenes.json" --used-scenes "$PLAN3_OUT/used.json" \
  --configs baseline alpha50_c128 grasp_retry_c128 preservation_c128 --shards 8 --gpu-name 'NVIDIA RTX A6000' --out "$PLAN3_OUT"
# Reuse the already-queued pilot with the same models, configurations and smoke scene.
S=${1:?Provide existing GPU pilot job ID}
[[ "$S" =~ ^[0-9]+$ ]]
"$PLAN3_PYTHON" - "$B/runs/plan3-stallfix128/manifest.json" "$PLAN3_OUT/manifest.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    parent = json.load(f)
with open(sys.argv[2]) as f:
    child = json.load(f)
for field in ('files', 'configs', 'task', 'gpu', 'smoke_scene'):
    if parent[field] != child[field]:
        raise ValueError(f'Existing smoke does not cover this run: {field}')
PY
export PLAN3_MODE=work
W=$(sbatch --parsable --dependency=afterok:$S --kill-on-invalid-dep=yes --constraint=48GBgpu --array=0-7 --time=00:25:00 \
  --output="$B/logs/plan3-stallfix128-fast-%A_%a.out" experiments/nlpgpu/plan3/work.sbatch)
R=$(sbatch --parsable --dependency=afterany:$W --output="$B/logs/plan3-stallfix128-fast-report-%j.out" \
  --wrap="cd '$PLAN3_REPO' && '$PLAN3_PYTHON' -m experiments.nlpgpu.plan3.run report --out '$PLAN3_OUT'")
echo "workers=$W report=$R"
