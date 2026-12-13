#!/bin/bash
#SBATCH --job-name=cis6280-hybrid
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
# hybrid.sbatch with one change, chosen by Amit: only 6 reserved scenes were left, so the other 6 are
# drawn at random (fixed seed) from benchmark scenes with no recorded exposure.
# Paired test on 12 unused development scenes: baseline, alpha50_c64, and three scoring/sampling challengers.
set -euo pipefail
B=/mnt/nlpgpu-io1/data/$USER/cis6280
export PLAN3_REPO="$B/plan3-hybrid-repo" PLAN3_OUT="$B/runs/plan3-hybrid" PLAN3_PYTHON="$B/venv/bin/python"
cd "$PLAN3_REPO"
export PYTHONPATH=.
mkdir -p "$PLAN3_OUT"
"$PLAN3_PYTHON" - "$B/runs" "$PLAN3_OUT" <<'PY'
import json, random, sys
from pathlib import Path
import numpy as np
root, out = map(Path, sys.argv[1:])
parent = json.loads((root/'plan3-sample75/manifest.json').read_text())
used = set(parent['excluded_scenes']) | set(parent['scenes'])
for p in root.glob('*/episodes/*.json'):  # every scene with a recorded episode, whatever the run
    used |= {int(v[1:]) for v in p.name.split('.') if v[:1] == 's' and v[1:].isdigit()}
# The preselected confirmation list is inside the sample's exclusion list: reserved, not run.
reserved = json.loads((root/'plan3-scenes/confirm.json').read_text())
ran = {int(v[1:]) for p in root.glob('*/episodes/*.json') for v in p.name.split('.') if v[:1] == 's' and v[1:].isdigit()}
fresh = [s for s in reserved if s not in ran]
assert len(fresh) == 6, fresh
with np.load(parent['files']['goals']['path']) as g:
    never = sorted(set(g['seeds'].tolist())-used-set(reserved)-ran)
assert len(never) == 50, len(never)
fresh += sorted(random.Random(20261213).sample(never, 6))
assert len(set(fresh)) == 12 and not set(fresh) & ran
(out/'scenes.json').write_text(json.dumps(fresh))
(out/'used.json').write_text(json.dumps(sorted(used-set(fresh))))
for k, v in parent['files'].items():
    (out/(k+'.json')).write_text(json.dumps(v['path']))
PY
asset() { "$PLAN3_PYTHON" -c 'import sys,json; print(json.load(open(sys.argv[1])))' "$PLAN3_OUT/$1.json"; }
"$PLAN3_PYTHON" -m experiments.nlpgpu.plan3.run init --phase regrasp \
  --policy "$(asset policy)" --world-model "$(asset world_model)" --goals "$(asset goals)" \
  --scenes "$PLAN3_OUT/scenes.json" --used-scenes "$PLAN3_OUT/used.json" \
  --configs baseline alpha50_c64 alpha50_c128 sustain2_c64 lookahead_c64 --shards 8 --gpu-name 'NVIDIA RTX A6000' --out "$PLAN3_OUT"
export PLAN3_MODE=smoke
S=$(sbatch --parsable --constraint=48GBgpu --time=00:20:00 --output="$B/logs/plan3-hybrid-smoke-%j.out" experiments/nlpgpu/plan3/work.sbatch)
export PLAN3_MODE=work
W=$(sbatch --parsable --dependency=afterok:$S --kill-on-invalid-dep=yes --constraint=48GBgpu --array=0-7 --time=01:00:00 \
  --output="$B/logs/plan3-hybrid-%A_%a.out" experiments/nlpgpu/plan3/work.sbatch)
R=$(sbatch --parsable --dependency=afterany:$W --output="$B/logs/plan3-hybrid-report-%j.out" \
  --wrap="cd '$PLAN3_REPO' && '$PLAN3_PYTHON' -m experiments.nlpgpu.plan3.run report --out '$PLAN3_OUT'")
echo "workers=$W report=$R"
