#!/bin/bash
#SBATCH --job-name=cis6280-state-dev
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
# 27 sample scenes the readout was NOT trained on, 3 seeds. Controls: recorded plan3-sample75 runs.
set -euo pipefail
B=/mnt/nlpgpu-io1/data/$USER/cis6280
export PLAN3_REPO="$B/plan3-state2-repo" PLAN3_OUT="$B/runs/plan3-state-dev" PLAN3_PYTHON="$B/venv/bin/python"
cd "$PLAN3_REPO"
export PYTHONPATH=.
mkdir -p "$PLAN3_OUT"
"$PLAN3_PYTHON" - "$B/runs" "$PLAN3_OUT" <<'PY'
import json, sys
from pathlib import Path
root, out = map(Path, sys.argv[1:])
m = json.loads((root/'plan3-sample75/manifest.json').read_text())
trained = {int(p.stem[1:]) for p in (root/'plan3-labels').glob('s*.npz')}
assert len(trained) == 48
(out/'scenes.json').write_text(json.dumps([s for s in m['scenes'] if s not in trained]))
for k, v in m['files'].items():
    (out/(k+'.json')).write_text(json.dumps(v['path']))
PY
asset() { "$PLAN3_PYTHON" -c 'import sys,json; print(json.load(open(sys.argv[1])))' "$PLAN3_OUT/$1.json"; }
"$PLAN3_PYTHON" -m experiments.nlpgpu.plan3.run init --phase state_dev \
  --policy "$(asset policy)" --world-model "$(asset world_model)" --goals "$(asset goals)" \
  --scenes "$PLAN3_OUT/scenes.json" --configs state_c64 rescue_c64 guard_c64 \
  --shards 12 --gpu-name 'NVIDIA RTX A6000' --out "$PLAN3_OUT"
export PLAN3_MODE=work
W=$(sbatch --parsable --constraint=48GBgpu --array=0-11 --time=01:30:00 \
  --output="$B/logs/plan3-state-dev-%A_%a.out" experiments/nlpgpu/plan3/work.sbatch)
echo "workers=$W"
