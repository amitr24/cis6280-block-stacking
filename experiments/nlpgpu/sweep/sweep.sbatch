#!/bin/bash
# Independent 1-GPU workers; any number can run, start late or be requeued.
#SBATCH --job-name=cis6280-sweep
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --array=0-7
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=20:00:00
#SBATCH --requeue
#SBATCH --output=/mnt/nlpgpu-io1/data/%u/cis6280/logs/%x-%A_%a.out
#SBATCH --open-mode=append
. /mnt/nlpgpu-io1/data/$USER/cis6280/sweep/env.sh
cd "$SWEEP_REPO"
python "$BASE/sweep/sweep.py" work
