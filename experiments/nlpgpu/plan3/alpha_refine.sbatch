#!/bin/bash
#SBATCH --job-name=cis6280-alpha-refine
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
# Eight matched tuning scenes: 24 episodes per arm.
set -euo pipefail
B=/mnt/nlpgpu-io1/data/$USER/cis6280
export PLAN3_REPO="$B/plan3-alpha-refine-repo" PLAN3_OUT="$B/runs/plan3-alpha-refine" PLAN3_PYTHON="$B/venv/bin/python"
cd "$PLAN3_REPO"
export PYTHONPATH=.
mkdir -p "$PLAN3_OUT"
"$PLAN3_PYTHON" - "$B/runs" "$PLAN3_OUT" <<'PY'
import json, random, sys
from pathlib import Path
root, out = map(Path, sys.argv[1:])
parent = json.loads((root/'plan3-reachable128/manifest.json').read_text())
small_screen = json.loads((root/'plan3-stallfix128-fast/manifest.json').read_text())
eligible = sorted(set(parent['scenes']) - set(small_screen['scenes']))
seed = 6280130
scenes = sorted(random.Random(seed).sample(eligible, 8))
(out/'scenes.json').write_text(json.dumps(scenes))
(out/'used.json').write_text(json.dumps(parent['excluded_scenes']))
(out/'draw.json').write_text(json.dumps(dict(seed=seed, eligible=len(eligible), parent=parent['id'])))
for k, v in parent['files'].items():
    (out/(k+'.json')).write_text(json.dumps(v['path']))
PY
asset() { "$PLAN3_PYTHON" -c 'import sys,json; print(json.load(open(sys.argv[1])))' "$PLAN3_OUT/$1.json"; }
"$PLAN3_PYTHON" -m experiments.nlpgpu.plan3.run init --phase alpha_refinement \
  --policy "$(asset policy)" --world-model "$(asset world_model)" --goals "$(asset goals)" \
  --scenes "$PLAN3_OUT/scenes.json" --used-scenes "$PLAN3_OUT/used.json" \
  --configs baseline alpha50_c128 alpha50_denoise_c128 alpha50_grad_c128 alpha50_grad_denoise_c128 --shards 8 --gpu-name 'NVIDIA RTX A6000' --out "$PLAN3_OUT"
export PLAN3_MODE=smoke
S=$(sbatch --parsable --constraint=48GBgpu --time=00:20:00 --output="$B/logs/plan3-alpha-refine-smoke-%j.out" experiments/nlpgpu/plan3/work.sbatch)
export PLAN3_MODE=work
W=$(sbatch --parsable --dependency=afterok:$S --kill-on-invalid-dep=yes --constraint=48GBgpu --array=0-7 --time=00:45:00 \
  --output="$B/logs/plan3-alpha-refine-%A_%a.out" experiments/nlpgpu/plan3/work.sbatch)
R=$(sbatch --parsable --dependency=afterany:$W --output="$B/logs/plan3-alpha-refine-report-%j.out" \
  --wrap="cd '$PLAN3_REPO' && '$PLAN3_PYTHON' -m experiments.nlpgpu.plan3.run report --out '$PLAN3_OUT'")
echo "workers=$W report=$R"
