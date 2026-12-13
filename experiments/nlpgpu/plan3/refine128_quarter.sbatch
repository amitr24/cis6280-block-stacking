#!/bin/bash
#SBATCH --job-name=cis6280-refine128-75
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
# Matched quarter benchmark: 75 scenes, 225 episodes per arm.
set -euo pipefail
B=/mnt/nlpgpu-io1/data/$USER/cis6280
export PLAN3_REPO="$B/plan3-refine128-75-repo" PLAN3_OUT="$B/runs/plan3-refine128-75" PLAN3_PYTHON="$B/venv/bin/python"
cd "$PLAN3_REPO"
export PYTHONPATH=.
mkdir -p "$PLAN3_OUT"
"$PLAN3_PYTHON" - "$B/runs" "$PLAN3_OUT" <<'PY'
import json, random, sys
from pathlib import Path
import numpy as np
root, out = map(Path, sys.argv[1:])
parent = json.loads((root/'plan3-hybrid/manifest.json').read_text())
probe = json.loads(Path('experiments/nlpgpu/plan3/linear_probe.json').read_text())
with np.load(parent['files']['goals']['path']) as goals:
    official = set(map(int, goals['seeds']))
reserved = official - set(parent['scenes']) - set(parent['excluded_scenes'])
probe_scenes = set(probe['train_scenes']) | set(probe['validation_scenes'])
excluded = reserved | probe_scenes
eligible = sorted(official - excluded)
if len(official) != 300 or len(eligible) < 75:
    raise ValueError('Expected frozen 300-scene benchmark and at least 75 eligible scenes')
seed = 6280128
scenes = sorted(random.Random(seed).sample(eligible, 75))
(out/'scenes.json').write_text(json.dumps(scenes))
(out/'used.json').write_text(json.dumps(sorted(excluded)))
(out/'draw.json').write_text(json.dumps(dict(seed=seed, eligible=len(eligible), reserved=sorted(reserved),
                                             probe_scenes=sorted(probe_scenes)), indent=2))
for k, v in parent['files'].items():
    (out/(k+'.json')).write_text(json.dumps(v['path']))
PY
asset() { "$PLAN3_PYTHON" -c 'import sys,json; print(json.load(open(sys.argv[1])))' "$PLAN3_OUT/$1.json"; }
"$PLAN3_PYTHON" -m experiments.nlpgpu.plan3.run init --phase refinement \
  --policy "$(asset policy)" --world-model "$(asset world_model)" --goals "$(asset goals)" \
  --scenes "$PLAN3_OUT/scenes.json" --used-scenes "$PLAN3_OUT/used.json" \
  --configs baseline alpha50_c64 alpha50_c128 alpha50_denoise_c128 probe_cost_c128 probe_grad_c128 probe_denoise_c128 probe_grad_denoise_c128 --shards 8 --gpu-name 'NVIDIA RTX A6000' --out "$PLAN3_OUT"
export PLAN3_MODE=smoke
S=$(sbatch --parsable --constraint=48GBgpu --time=00:20:00 --output="$B/logs/plan3-refine128-75-smoke-%j.out" experiments/nlpgpu/plan3/work.sbatch)
export PLAN3_MODE=work
W=$(sbatch --parsable --dependency=afterok:$S --kill-on-invalid-dep=yes --constraint=48GBgpu --array=0-7 --time=09:00:00 \
  --output="$B/logs/plan3-refine128-75-%A_%a.out" experiments/nlpgpu/plan3/work.sbatch)
R=$(sbatch --parsable --dependency=afterany:$W --output="$B/logs/plan3-refine128-75-report-%j.out" \
  --wrap="cd '$PLAN3_REPO' && '$PLAN3_PYTHON' -m experiments.nlpgpu.plan3.run report --out '$PLAN3_OUT'")
echo "workers=$W report=$R"
