#!/usr/bin/env bash
#SBATCH --job-name=cis6280-screen
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --output=/mnt/nlpgpu-io1/data/%u/cis6280/logs/%x-%j.out
# Full screen: 8 configs x 3 scenes x policy seeds 0,2,3 = 72 episodes, one worker per allocated GPU.
# Resumable: resubmit the same script and it skips finished episodes (same output dir, code, GPU model, 4 GPUs).
set -euo pipefail
. /mnt/nlpgpu-io1/data/$USER/cis6280/common_env.sh
cd "$BASE"
# EGL lists every GPU on the node; map each allocated CUDA id to its EGL index by UUID (see gpu_probe.py).
MAP=$(python gpu_probe.py | tee /dev/stderr | sed -n 's/^EGL_MAP //p'); export CIS6280_EGL_MAP="$MAP"
# Only change to the official evaluator's worker setup: use that EGL index instead of reusing the CUDA id.
EV=$CIS6280_ROOT/assignment/training/planning/evaluate.py
grep -q CIS6280_EGL_MAP "$EV" || sed -i "s/os.environ\['MUJOCO_EGL_DEVICE_ID'\] = str(gpu)/os.environ['MUJOCO_EGL_DEVICE_ID'] = str(json.loads(os.environ.get('CIS6280_EGL_MAP', '{}')).get(str(gpu), gpu))/" "$EV"
grep -n "MUJOCO_EGL_DEVICE_ID" "$EV"; grep -q CIS6280_EGL_MAP "$EV" || { echo "ABORT: evaluator patch failed"; exit 1; }
nvidia-smi --query-gpu=name --format=csv,noheader | grep -qv "A6000" && echo "WARNING: non-A6000 GPU; agent_s comparable only within this run" || true
export CIS6280_OUT=${CIS6280_OUT:-$BASE/runs/planner_cluster_screen} CIS6280_BUNDLE=1
unset CIS6280_SELECTED CIS6280_SCENES
python run_notebook.py "$BASE/cis6280_multigpu_minimal_screen.ipynb"
echo "SCREEN DONE out=$CIS6280_OUT"
