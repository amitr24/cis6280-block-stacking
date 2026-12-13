#!/bin/bash
#SBATCH --job-name=cis6280-alpha-grad75
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
# Conditional follow-up on the original 75 scenes.
set -euo pipefail
B=/mnt/nlpgpu-io1/data/$USER/cis6280
export PLAN3_REPO="$B/plan3-alpha-grad75-repo" PLAN3_OUT="$B/runs/plan3-alpha-grad75" PLAN3_PYTHON="$B/venv/bin/python"
cd "$PLAN3_REPO"
export PYTHONPATH=.
mkdir -p "$PLAN3_OUT"
decision=0
"$PLAN3_PYTHON" - "$B/runs" "$PLAN3_OUT" <<'PY' || decision=$?
import json, sys
from pathlib import Path
root, out = map(Path, sys.argv[1:])
parent = json.loads((root/'plan3-reachable128/manifest.json').read_text())
source = root/'plan3-alpha-refine'
screen = json.loads((source/'manifest.json').read_text())
report = json.loads((source/'summary.json').read_text())
pilot = json.loads((source/'compute_gate.json').read_text())
if len(parent['scenes']) != 75 or len(screen['scenes']) != 8 or parent['seeds'] != [0, 2, 3]:
    raise ValueError('Unexpected prior scene or seed count')
if (screen['seeds'] != parent['seeds'] or screen['files'] != parent['files']
        or not set(screen['scenes']) <= set(parent['scenes']) or report['manifest'] != screen['id']):
    raise ValueError('Screen and larger comparison do not use the expected frozen inputs')
results = {r['name']: r for r in report['results']}
controls = ('baseline', 'alpha50_c128', 'alpha50_grad_c128')
if any(results[n]['n'] != 24 or results[n]['expected'] != 24 for n in controls):
    raise ValueError('The screen needs all 24 episodes for gradients and both controls')
grad = results['alpha50_grad_c128']
comparison = grad['comparisons']['alpha50_c128']
compute = grad['comparisons']['baseline']
if comparison['paired_scenes'] != 8 or compute['paired_scenes'] != 8:
    raise ValueError('The screen needs eight complete paired scenes')
if comparison['delta'] <= 0 or compute['ratio'] > 3 or pilot['ratios']['alpha50_grad_c128'] > 2.7:
    print(f'Follow-up skipped: paired delta {comparison["delta"]:+.4f}, compute {compute["ratio"]:.3f}x', flush=True)
    sys.exit(20)
(out/'scenes.json').write_text(json.dumps(parent['scenes']))
(out/'used.json').write_text(json.dumps(parent['excluded_scenes']))
(out/'promotion.json').write_text(json.dumps(dict(screen_manifest=screen['id'], prior_manifest=parent['id'],
    screen_scenes=screen['scenes'], paired_delta=comparison['delta'], screen_mean=grad['mean'],
    screen_compute_ratio=compute['ratio'])))
for k, v in parent['files'].items():
    (out/(k+'.json')).write_text(json.dumps(v['path']))
PY
if [[ $decision == 20 ]]; then exit 0; fi
if [[ $decision != 0 ]]; then exit "$decision"; fi
asset() { "$PLAN3_PYTHON" -c 'import sys,json; print(json.load(open(sys.argv[1])))' "$PLAN3_OUT/$1.json"; }
"$PLAN3_PYTHON" -m experiments.nlpgpu.plan3.run init --phase alpha_refinement \
  --policy "$(asset policy)" --world-model "$(asset world_model)" --goals "$(asset goals)" \
  --scenes "$PLAN3_OUT/scenes.json" --used-scenes "$PLAN3_OUT/used.json" \
  --configs baseline alpha50_c128 alpha50_grad_c128 --shards 8 --gpu-name 'NVIDIA RTX A6000' --out "$PLAN3_OUT"
export PLAN3_MODE=smoke
S=$(sbatch --parsable --constraint=48GBgpu --time=00:20:00 --output="$B/logs/plan3-alpha-grad75-smoke-%j.out" experiments/nlpgpu/plan3/work.sbatch)
export PLAN3_MODE=work
W=$(sbatch --parsable --dependency=afterok:$S --kill-on-invalid-dep=yes --constraint=48GBgpu --array=0-7 --time=04:00:00 \
  --output="$B/logs/plan3-alpha-grad75-%A_%a.out" experiments/nlpgpu/plan3/work.sbatch)
R=$(sbatch --parsable --dependency=afterany:$W --output="$B/logs/plan3-alpha-grad75-report-%j.out" \
  --wrap="cd '$PLAN3_REPO' && '$PLAN3_PYTHON' -m experiments.nlpgpu.plan3.run report --out '$PLAN3_OUT'")
echo "workers=$W report=$R"
