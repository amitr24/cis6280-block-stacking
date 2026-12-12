#!/bin/bash
# Existing NLP cluster settings; override via sbatch flags if allocation policy changes.
#SBATCH --job-name=cis6280-plan3
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=20:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
: "${PLAN3_REPO:?set isolated checkout path}"
: "${PLAN3_OUT:?set persistent manifest directory}"
: "${PLAN3_PYTHON:?set activated environment python path}"
: "${CUDA_VISIBLE_DEVICES:?scheduler must assign a GPU}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PLAN3_REPO"
cd "$PLAN3_REPO"
"$PLAN3_PYTHON" -c 'import os; assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == 1, "one allocated GPU per worker required"'
# This existing probe checks CUDA/EGL correspondence by UUID and actually renders.
MAP=$("$PLAN3_PYTHON" experiments/nlpgpu/gpu_probe.py | tee /dev/stderr | sed -n 's/^EGL_MAP //p')
export MUJOCO_EGL_DEVICE_ID=$("$PLAN3_PYTHON" -c 'import json,sys; m=json.loads(sys.argv[1]); assert len(m)==1; print(next(iter(m.values())))' "$MAP")
MODE=${PLAN3_MODE:-work}
if [ "$MODE" = smoke ]; then
  "$PLAN3_PYTHON" -m experiments.nlpgpu.plan3.run smoke --out "$PLAN3_OUT"
else
  "$PLAN3_PYTHON" -m experiments.nlpgpu.plan3.run work --out "$PLAN3_OUT" --shard "${SLURM_ARRAY_TASK_ID:?array index required}"
fi
