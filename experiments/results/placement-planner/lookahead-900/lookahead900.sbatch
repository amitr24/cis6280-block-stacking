#!/bin/bash
#SBATCH --job-name=lookahead900
#SBATCH -A p_nlp
#SBATCH -p p_nlp
#SBATCH --gres=gpu:2
#SBATCH --constraint=48GBgpu
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=00:55:00
set -euo pipefail
cd /mnt/nlpgpu-io1/data/amitr24/cis6280
B=$PWD
export PATH=$B/venv/bin:$PATH
cd lookahead32-repo
export PYTHONPATH=$PWD CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1
export PLACEMENT_WORKERS=2
PLACEMENT_SHARD=$SLURM_ARRAY_TASK_ID
python -c 'import torch; assert torch.cuda.device_count()==int(__import__("os").environ["PLACEMENT_WORKERS"]) and all(torch.cuda.get_device_name(i)=="NVIDIA RTX A6000" for i in range(torch.cuda.device_count()))'
cfg=$(python -c 'import json; print(json.dumps(dict(json.load(open("experiments/official/config.json")),reserve=16,ahead=True)))')
out="$B/runs/lookahead900-$SLURM_ARRAY_JOB_ID/$PLACEMENT_SHARD"
mkdir -p "$out"
export PLACEMENT_OUT="$out"
git diff > "$out/evaluator.patch"
cp experiments/official/{subgoal_lookahead,placement_budget,fixed_budget}.py "$out/"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > "$out/gpus.csv"
case "$PLACEMENT_SHARD" in
  0) chunks=('0 0 32');;
  1) chunks=('0 64 27');;
  2) chunks=('0 91 27');;
  3) chunks=('0 118 27');;
  4) chunks=('0 145 27');;
  5) chunks=('0 172 27');;
  6) chunks=('0 199 27');;
  7) chunks=('0 226 27');;
  8) chunks=('0 253 27');;
  9) chunks=('0 280 20');;
  10) chunks=('2 0 32');;
  11) chunks=('2 64 27');;
  12) chunks=('2 91 27');;
  13) chunks=('2 118 27');;
  14) chunks=('2 145 27');;
  15) chunks=('2 172 27');;
  16) chunks=('2 199 27');;
  17) chunks=('2 226 27');;
  18) chunks=('2 253 27');;
  19) chunks=('2 280 20');;
  20) chunks=('3 0 32');;
  21) chunks=('3 64 27');;
  22) chunks=('3 91 27');;
  23) chunks=('3 118 27');;
  24) chunks=('3 145 27');;
  25) chunks=('3 172 27');;
  26) chunks=('3 199 27');;
  27) chunks=('3 226 27');;
  28) chunks=('3 253 27');;
  29) chunks=('3 280 20');;
  30) chunks=('0 32 32');;
  31) chunks=('2 32 32');;
  32) chunks=('3 32 32');;
esac
for chunk in "${chunks[@]}"; do
    read -r seed offset count <<< "$chunk"
    start=$(python - "$B" "$seed" "$offset" <<'PY'
import json,sys
from pathlib import Path
base, seed, offset = sys.argv[1:]
root = Path(base)/'runs'/'official-dm-34f90ce'
report, = [p for p in root.glob('*.json') if json.loads(p.read_text())['sample_seed']==int(seed)]
print(json.loads(report.read_text())['episodes'][int(offset)]['scene_seed'])
PY
)
    python -m assignment.training.planning.evaluate p/policy.pt --world-model w/model.pt --kind goal --goals g/goals.npz       --start-seed "$start" --scenes "$count" --target-count 4 --horizon 1795 --sample-seeds "$seed" --configs "$cfg"       --gpus "$CUDA_VISIBLE_DEVICES" --workers "$PLACEMENT_WORKERS" --out-dir "$out"
done
