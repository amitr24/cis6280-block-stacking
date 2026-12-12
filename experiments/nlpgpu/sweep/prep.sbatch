#!/bin/bash
# Repo copy + subgoals for 60 unscored scenes + one short test episode per config.
#SBATCH --job-name=cis6280-prep
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/nlpgpu-io1/data/%u/cis6280/logs/%x-%j.out
. /mnt/nlpgpu-io1/data/$USER/cis6280/sweep/env.sh
if [ ! -d "$SWEEP_REPO" ]; then
  rm -rf "$SWEEP_REPO.tmp"; cp -a "$CIS6280_ROOT" "$SWEEP_REPO.tmp"; mv "$SWEEP_REPO.tmp" "$SWEEP_REPO"
fi
T=$SWEEP_REPO/assignment/training
cp sweep/policy.py "$T/training/policy.py"
cp sweep/agent.py sweep/refined_agent.py sweep/sweep_agent.py "$T/planning/"
cd "$SWEEP_REPO"
if [ ! -f "$SWEEP_GOALS" ]; then
  python -m assignment.training.planning.goals --out "$(dirname "$SWEEP_GOALS")" --start-seed 103242 --scenes 60 \
      --every 80 --gpus "$EGL" --workers 8
fi
python "$BASE/sweep/sweep.py" smoke
echo "PREP DONE"
