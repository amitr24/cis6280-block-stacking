#!/usr/bin/env bash
#SBATCH --job-name=cis6280-smoke
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/nlpgpu-io1/data/%u/cis6280/logs/%x-%j.out
# Smoke test: GPU/EGL mapping probe, then baseline + cem_medium on 1 scene x policy seeds 0,2,3 (6 episodes).
set -euo pipefail
. /mnt/nlpgpu-io1/data/$USER/cis6280/common_env.sh
cd "$BASE"
python gpu_probe.py
export CIS6280_OUT=$BASE/runs/smoke_$SLURM_JOB_ID CIS6280_SELECTED=baseline,cem_medium CIS6280_SCENES=1
python run_notebook.py "$BASE/cis6280_multigpu_minimal_screen.ipynb"
echo "SMOKE DONE out=$CIS6280_OUT"
