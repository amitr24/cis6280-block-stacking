#!/bin/bash
#SBATCH --job-name=cis6280-state-pilot
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --gres=gpu:1
#SBATCH --constraint=48GBgpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --array=0-7
set -euo pipefail
B=/mnt/nlpgpu-io1/data/$USER/cis6280
cd "$B/plan3-state-repo"
export PYTHONPATH=. CUBLAS_WORKSPACE_CONFIG=:4096:8 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
PY="$B/venv/bin/python"
MAP=$("$PY" experiments/nlpgpu/gpu_probe.py | tee /dev/stderr | sed -n 's/^EGL_MAP //p')
export MUJOCO_EGL_DEVICE_ID=$("$PY" -c 'import json,sys; m=json.loads(sys.argv[1]); assert len(m)==1; print(next(iter(m.values())))' "$MAP")
"$PY" -m experiments.nlpgpu.plan3.state_pilot "$B/runs/plan3-sample75" "$B/runs/plan3-labels" "$B/runs/${OUT:-plan3-state-pilot}" --shard "$SLURM_ARRAY_TASK_ID"
