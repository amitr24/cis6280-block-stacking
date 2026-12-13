#!/bin/bash
#SBATCH --job-name=cis6280-probe
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
# Exploratory reuse of six locked hybrid scenes; 54 episodes, three arms.
set -euo pipefail
B=/mnt/nlpgpu-io1/data/$USER/cis6280
export PLAN3_REPO="$B/plan3-probe-repo" PLAN3_OUT="$B/runs/plan3-probe" PLAN3_PYTHON="$B/venv/bin/python"
cd "$PLAN3_REPO"
export PYTHONPATH=.
mkdir -p "$PLAN3_OUT"
"$PLAN3_PYTHON" - "$B/runs" "$PLAN3_OUT" <<'PY'
import json, sys
from pathlib import Path
root, out = map(Path, sys.argv[1:])
parent = json.loads((root/'plan3-hybrid/manifest.json').read_text())
assert len(parent['scenes']) == 12
# Prespecified first six from the locked hybrid list: exploratory reuse.
# Leave the 44 untouched scenes for confirmation. Do not filter by outcomes.
(out/'scenes.json').write_text(json.dumps(parent['scenes'][:6]))
(out/'used.json').write_text(json.dumps(sorted(set(parent['excluded_scenes']) | set(parent['scenes']))))
for k, v in parent['files'].items():
    (out/(k+'.json')).write_text(json.dumps(v['path']))
PY
"$PLAN3_PYTHON" -m experiments.nlpgpu.plan3.linear_probe "$B/runs/plan3-labels" "$B/runs/plan3-hybrid/manifest.json" experiments/nlpgpu/plan3/linear_probe.pt
asset() { "$PLAN3_PYTHON" -c 'import sys,json; print(json.load(open(sys.argv[1])))' "$PLAN3_OUT/$1.json"; }
"$PLAN3_PYTHON" -m experiments.nlpgpu.plan3.run init --phase selection_tuning \
  --policy "$(asset policy)" --world-model "$(asset world_model)" --goals "$(asset goals)" \
  --scenes "$PLAN3_OUT/scenes.json" --used-scenes "$PLAN3_OUT/used.json" \
  --configs baseline alpha50_c64 probe_c64 --shards 8 --gpu-name 'NVIDIA RTX A6000' --out "$PLAN3_OUT"
export PLAN3_MODE=smoke
S=$(sbatch --parsable --constraint=48GBgpu --time=00:20:00 --output="$B/logs/plan3-probe-smoke-%j.out" experiments/nlpgpu/plan3/work.sbatch)
export PLAN3_MODE=work
W=$(sbatch --parsable --dependency=afterok:$S --kill-on-invalid-dep=yes --constraint=48GBgpu --array=0-7 --time=01:00:00 \
  --output="$B/logs/plan3-probe-%A_%a.out" experiments/nlpgpu/plan3/work.sbatch)
R=$(sbatch --parsable --dependency=afterany:$W --output="$B/logs/plan3-probe-report-%j.out" \
  --wrap="cd '$PLAN3_REPO' && '$PLAN3_PYTHON' -m experiments.nlpgpu.plan3.run report --out '$PLAN3_OUT'")
echo "workers=$W report=$R"
