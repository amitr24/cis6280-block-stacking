#!/bin/bash
#SBATCH --job-name=cis6280-placement-refine
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
# Eight matched tuning scenes for release and adaptive gradients.
set -euo pipefail
B=/mnt/nlpgpu-io1/data/$USER/cis6280
export PLAN3_REPO="$B/plan3-placement-refine-repo" PLAN3_OUT="$B/runs/plan3-placement-refine" PLAN3_PYTHON="$B/venv/bin/python"
cd "$PLAN3_REPO"
export PYTHONPATH=.
mkdir -p "$PLAN3_OUT"
"$PLAN3_PYTHON" - "$B/runs" "$PLAN3_OUT" <<'PY'
import json, random, sys
from pathlib import Path
root, out = map(Path, sys.argv[1:])
parent = json.loads((root/'plan3-reachable128/manifest.json').read_text())
previous = ('plan3-alpha-refine', 'plan3-stallfix128-fast')
used = set().union(*(json.loads((root/n/'manifest.json').read_text())['scenes'] for n in previous))
seed = 6280131
scenes = sorted(random.Random(seed).sample(sorted(set(parent['scenes']) - used), 8))
(out/'scenes.json').write_text(json.dumps(scenes))
(out/'used.json').write_text(json.dumps(parent['excluded_scenes']))
(out/'draw.json').write_text(json.dumps(dict(seed=seed, parent=parent['id'])))
for k, v in parent['files'].items():
    (out/(k+'.json')).write_text(json.dumps(v['path']))
PY
configs=(baseline alpha50_c128 alpha50_grad_c128 alpha50_grad_adaptive_c128)
if [[ -f experiments/nlpgpu/plan3/release_probe.json ]] || \
   OPENBLAS_NUM_THREADS=1 "$PLAN3_PYTHON" -m experiments.nlpgpu.plan3.release_probe \
    "$B/runs/plan3-labels" experiments/nlpgpu/plan3/linear_probe.json experiments/nlpgpu/plan3/release_probe.pt; then
  if "$PLAN3_PYTHON" -c 'import json; p=json.load(open("experiments/nlpgpu/plan3/release_probe.json")); assert all((p[k]["recall"]+p[k]["specificity"])/2>=.60 for k in ("real","one_step"))'; then
    configs+=(alpha50_grad_release_c128)
  else
    echo 'Release arm skipped: held-out probe balanced accuracy below 0.60'
  fi
else
  echo 'Release arm skipped: probe fit or validation failed'
fi
asset() { "$PLAN3_PYTHON" -c 'import sys,json; print(json.load(open(sys.argv[1])))' "$PLAN3_OUT/$1.json"; }
"$PLAN3_PYTHON" -m experiments.nlpgpu.plan3.run init --phase alpha_refinement \
  --policy "$(asset policy)" --world-model "$(asset world_model)" --goals "$(asset goals)" \
  --scenes "$PLAN3_OUT/scenes.json" --used-scenes "$PLAN3_OUT/used.json" \
  --configs "${configs[@]}" --shards 8 --gpu-name 'NVIDIA RTX A6000' --out "$PLAN3_OUT"
export PLAN3_MODE=smoke
S=$(sbatch --parsable --constraint=48GBgpu --time=00:20:00 --output="$B/logs/plan3-placement-refine-smoke-%j.out" experiments/nlpgpu/plan3/work.sbatch)
export PLAN3_MODE=work
W=$(sbatch --parsable --dependency=afterok:$S --kill-on-invalid-dep=yes --constraint=48GBgpu --array=0-7 --time=00:45:00 \
  --output="$B/logs/plan3-placement-refine-%A_%a.out" experiments/nlpgpu/plan3/work.sbatch)
R=$(sbatch --parsable --dependency=afterany:$W --output="$B/logs/plan3-placement-refine-report-%j.out" \
  --wrap="cd '$PLAN3_REPO' && '$PLAN3_PYTHON' -m experiments.nlpgpu.plan3.run report --out '$PLAN3_OUT'")
F=$(sbatch --parsable --dependency=afterany:$R \
  --output="$B/logs/plan3-overnight-launch-%j.out" experiments/nlpgpu/plan3/overnight.sbatch)
echo "smoke=$S workers=$W report=$R overnight_selector=$F"
