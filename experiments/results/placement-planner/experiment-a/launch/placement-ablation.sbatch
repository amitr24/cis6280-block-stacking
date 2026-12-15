#!/bin/bash
#SBATCH --job-name=placement-ablation
#SBATCH -A p_nlp
#SBATCH -p p_nlp
#SBATCH --gres=gpu:8
#SBATCH --constraint=48GBgpu
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=01:35:00
set -euo pipefail
cd /mnt/nlpgpu-io1/data/amitr24/cis6280
B=$PWD
export PATH=$B/venv/bin:$PATH
cd placement-ablation-repo
export PYTHONPATH=$PWD CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1
python -c 'import torch; assert torch.cuda.device_count()==int(__import__("os").environ["PLACEMENT_WORKERS"]) and all(torch.cuda.get_device_name(i)=="NVIDIA RTX A6000" for i in range(torch.cuda.device_count()))'
cfg=$(python - "$SLURM_ARRAY_TASK_ID" <<'PYCFG'
import json,sys
cfg=json.load(open('experiments/official/config.json'))
base=dict(candidates=16,generate=16,execute=1,tau=.25)
alpha=dict(base,scoring=True,mode='alpha',clip=False)
arms=[base,alpha,dict(alpha,clip=True),dict(alpha,candidates=128,clip=True),
      *[dict(cfg,budget=47,components=name) for name in ('plain','diversity','memory')]]
print(json.dumps(arms[int(sys.argv[1])//3]))

PYCFG
)
out="$B/runs/placement-ablation-$SLURM_ARRAY_JOB_ID/$SLURM_ARRAY_TASK_ID"
mkdir -p "$out"
export PLACEMENT_OUT="$out"
git diff > "$out/evaluator.patch"
cp experiments/official/{component_ablation,fixed_budget,agent,trio}.py "$out/"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > "$out/gpus.csv"
seeds=(0 2 3)
chunks=("${seeds[SLURM_ARRAY_TASK_ID % 3]} 64 32")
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
