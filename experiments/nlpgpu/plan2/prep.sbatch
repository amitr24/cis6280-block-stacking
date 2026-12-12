#!/bin/bash
# Repo copy, subgoals for 70 new scenes, scorer training and check, then one short episode per config.
#SBATCH --job-name=cis6280-prep2
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/nlpgpu-io1/data/%u/cis6280/logs/%x-%j.out
. /mnt/nlpgpu-io1/data/$USER/cis6280/plan2/env.sh
if [ ! -d "$SWEEP_REPO" ]; then
  rm -rf "$SWEEP_REPO.tmp"; cp -a "$BASE/sweep-repo" "$SWEEP_REPO.tmp"; mv "$SWEEP_REPO.tmp" "$SWEEP_REPO"
fi
cp plan2/value.py plan2/plan_agent.py "$SWEEP_REPO/assignment/training/planning/"
cd "$SWEEP_REPO"
if [ ! -f "$SWEEP_GOALS" ]; then
  python -m assignment.training.planning.goals --out "$(dirname "$SWEEP_GOALS")" --start-seed 103818 --scenes 70 \
      --every 80 --gpus "$EGL" --workers 8
fi
if [ ! -f "$PLAN2_VALUE" ]; then
  # ~2.9 GB from the course dataset, plus 10 on-policy files from training scenes (~105 MB)
  D=$(python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download('YongYong/cis6280-stack-datasets-v2', repo_type='dataset', allow_patterns=[
    'derived/latents-smwm-c3/*', 'derived/jepa-cache-4cube-20k/index.json', 'onpolicy-smwm-c3/train-r00*-00000.npz']))
PY
)
  python "$BASE/plan2/train_value.py" --index "$D/derived/jepa-cache-4cube-20k/index.json" \
      --latents "$D/derived/latents-smwm-c3/latents.f16" --world-model "$SWEEP_WM" --out "$(dirname "$PLAN2_VALUE")" \
      --onpolicy "$D"/onpolicy-smwm-c3/train-r00*-00000.npz
fi
python "$BASE/plan2/run.py" smoke
echo "PREP DONE"
