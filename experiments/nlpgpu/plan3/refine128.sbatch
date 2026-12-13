#!/bin/bash
#SBATCH --job-name=cis6280-refine128-12
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
# Exploratory reuse of 12 locked hybrid scenes; 288 episodes, eight arms.
set -euo pipefail
B=/mnt/nlpgpu-io1/data/$USER/cis6280
export PLAN3_REPO="$B/plan3-refine128-12-repo" PLAN3_OUT="$B/runs/plan3-refine128-12" PLAN3_PYTHON="$B/venv/bin/python"
cd "$PLAN3_REPO"
export PYTHONPATH=.
mkdir -p "$PLAN3_OUT"
"$PLAN3_PYTHON" - "$B/runs" "$PLAN3_OUT" <<'PY'
import json, sys
from pathlib import Path
root, out = map(Path, sys.argv[1:])
parent = json.loads((root/'plan3-hybrid/manifest.json').read_text())
assert len(parent['scenes']) == 12
# Use the entire locked hybrid list to increase paired coverage.
# Leave the 44 untouched scenes for confirmation. Do not filter by outcomes.
(out/'scenes.json').write_text(json.dumps(parent['scenes']))
(out/'used.json').write_text(json.dumps(sorted(set(parent['excluded_scenes']) | set(parent['scenes']))))
for k, v in parent['files'].items():
    (out/(k+'.json')).write_text(json.dumps(v['path']))
PY
asset() { "$PLAN3_PYTHON" -c 'import sys,json; print(json.load(open(sys.argv[1])))' "$PLAN3_OUT/$1.json"; }
"$PLAN3_PYTHON" -m experiments.nlpgpu.plan3.run init --phase refinement \
  --policy "$(asset policy)" --world-model "$(asset world_model)" --goals "$(asset goals)" \
  --scenes "$PLAN3_OUT/scenes.json" --used-scenes "$PLAN3_OUT/used.json" \
  --configs baseline alpha50_c64 alpha50_c128 alpha50_denoise_c128 probe_cost_c128 probe_grad_c128 probe_denoise_c128 probe_grad_denoise_c128 --shards 8 --gpu-name 'NVIDIA RTX A6000' --out "$PLAN3_OUT"
export PLAN3_MODE=smoke
S=$(sbatch --parsable --constraint=48GBgpu --time=00:20:00 --output="$B/logs/plan3-refine128-12-smoke-%j.out" experiments/nlpgpu/plan3/work.sbatch)
export PLAN3_MODE=work
W=$(sbatch --parsable --dependency=afterok:$S --kill-on-invalid-dep=yes --constraint=48GBgpu --array=0-7 --time=02:00:00 \
  --output="$B/logs/plan3-refine128-12-%A_%a.out" experiments/nlpgpu/plan3/work.sbatch)
R=$(sbatch --parsable --dependency=afterany:$W --output="$B/logs/plan3-refine128-12-report-%j.out" \
  --wrap="cd '$PLAN3_REPO' && '$PLAN3_PYTHON' -m experiments.nlpgpu.plan3.run report --out '$PLAN3_OUT'")
echo "workers=$W report=$R"
