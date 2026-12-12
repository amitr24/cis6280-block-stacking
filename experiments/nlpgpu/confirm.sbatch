#!/bin/bash
# Confirmation round: 4 configs x 10 scenes x policy seeds 0,2,3 = 120 episodes.
# A job array: one config per task, one GPU per task, so each task can start as soon
# as any single GPU frees up (4-GPU single jobs waited hours on Priority).
# Submit from the project dir:   sbatch confirm.sbatch
# Analyse when all tasks finish: python analyze_confirm.py
#SBATCH --job-name=cis6280-confirm
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/mnt/nlpgpu-io1/data/%u/cis6280/logs/%x-%A_%a.out
set -euo pipefail
. /mnt/nlpgpu-io1/data/$USER/cis6280/common_env.sh
cd "$BASE"

CONFIGS=(baseline denoise_medium local_correlated beam4x4)
NAME=${CONFIGS[$SLURM_ARRAY_TASK_ID]}
# Budget-sized beam: same as beam4x8 but 4 suffixes per beam (16 instead of 32).
export CIS6280_EXTRA='{"beam4x4":{"beam":4,"beam_branch":4}}'
# 100035 and 100038 requested; the other 8 drawn from the val split (seed 2027),
# excluding them and the 3 screen scenes (100085, 100558, 102725).
export CIS6280_SCENE_LIST=100035,100038,100069,100258,100492,100967,101260,101573,101647,102085
export CIS6280_SELECTED=$NAME CIS6280_SCREEN_ONLY=1
export CIS6280_OUT=$BASE/runs/confirm10/$NAME
unset CIS6280_SCENES CIS6280_DRAW CIS6280_BUNDLE
mkdir -p "$CIS6280_OUT"

# Tasks share the repo checkout: stagger start-up so they don't all write it at once.
sleep $((SLURM_ARRAY_TASK_ID * 45))

MAP=$(python gpu_probe.py | tee /dev/stderr | sed -n 's/^EGL_MAP //p'); export CIS6280_EGL_MAP="$MAP"
EV=$CIS6280_ROOT/assignment/training/planning/evaluate.py
grep -q CIS6280_EGL_MAP "$EV" || { echo "ABORT: evaluator EGL patch missing (run screen.sbatch once first)"; exit 1; }
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "$GPU $(hostname)" > "$CIS6280_OUT/gpu.txt"
echo "TASK $SLURM_ARRAY_TASK_ID config=$NAME gpu=$GPU node=$(hostname)"
echo "$GPU" | grep -q A6000 || echo "WARNING: non-A6000 GPU; this config's agent_s is not comparable to the others"

python run_notebook.py "$BASE/cis6280_multigpu_minimal_screen.ipynb"
echo "CONFIRM DONE config=$NAME out=$CIS6280_OUT"
