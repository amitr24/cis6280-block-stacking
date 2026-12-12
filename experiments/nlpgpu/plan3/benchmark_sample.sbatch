#!/bin/bash
#SBATCH --job-name=cis6280-sample
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
set -euo pipefail
B=/mnt/nlpgpu-io1/data/$USER/cis6280
export PLAN3_REPO="$B/plan3-sample-repo" PLAN3_OUT="$B/runs/plan3-sample75" PLAN3_PYTHON="$B/venv/bin/python"
cd "$PLAN3_REPO"
export PYTHONPATH=.
if [[ "${1:-}" == schedule ]]; then
  report=$(sed -n 's/^validation workers=[0-9]* report=\([0-9]*\)$/\1/p' "$B/logs/plan3-validation-select-185057.out")
  [[ "$report" =~ ^[0-9]+$ ]]
  sbatch --parsable --dependency=afterok:"$report" --kill-on-invalid-dep=yes \
    --output="$B/logs/plan3-sample-launch-%j.out" experiments/nlpgpu/plan3/benchmark_sample.sbatch
  exit
fi
winner=$("$PLAN3_PYTHON" - "$B/runs/plan3-research-validate" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
rows = json.loads((root/'summary.json').read_text())['results']
if any(r['n'] != r['expected'] for r in rows):
    raise SystemExit('Validation is incomplete')
choices = [r for r in rows if r['comparisons']['baseline']['ratio'] <= 3]
winner = max(choices, key=lambda r: (r['mean'], -r['comparisons']['baseline']['ratio']))
print(winner['name'])
PY
)
asset() { "$PLAN3_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["files"][sys.argv[2]]["path"])' "$B/runs/plan3-research/manifest.json" "$1"; }
configs=(baseline)
if [[ "$winner" != baseline ]]; then configs+=("$winner"); fi
"$PLAN3_PYTHON" -m experiments.nlpgpu.plan3.run init --phase benchmark_sample \
  --policy "$(asset policy)" --world-model "$(asset world_model)" --goals "$(asset goals)" \
  --scenes "$PLAN3_OUT/scenes.json" --used-scenes "$PLAN3_OUT/used.json" \
  --configs "${configs[@]}" --shards 8 --gpu-name 'NVIDIA RTX A6000' --out "$PLAN3_OUT"
export PLAN3_MODE=work
W=$(sbatch --parsable --constraint=48GBgpu --array=0-7 --time=02:30:00 \
  --output="$B/logs/plan3-sample-%A_%a.out" experiments/nlpgpu/plan3/work.sbatch)
R=$(sbatch --parsable --dependency=afterany:$W --output="$B/logs/plan3-sample-report-%j.out" \
  --wrap="cd '$PLAN3_REPO' && '$PLAN3_PYTHON' -m experiments.nlpgpu.plan3.run report --out '$PLAN3_OUT'")
echo "finalist=$winner workers=$W report=$R"
