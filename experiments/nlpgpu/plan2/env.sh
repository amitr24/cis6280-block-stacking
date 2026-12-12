# Sourced by the round 2 jobs. Own repo copy and output folder; round 1 is not touched.
set -euo pipefail
. /mnt/nlpgpu-io1/data/$USER/cis6280/common_env.sh
cd "$BASE"
export SWEEP_REPO=$BASE/plan2-repo SWEEP_OUT=$BASE/runs/plan2
export SWEEP_GOALS=$SWEEP_OUT/goals/goals.npz PLAN2_VALUE=$SWEEP_OUT/value/value.pt
export PYTHONPATH=$SWEEP_REPO
mkdir -p "$SWEEP_OUT"
hf() { python -c "import sys; from huggingface_hub import hf_hub_download as d; print(d('YongYong/cis6280-stack-world-models-v2', sys.argv[1]))" "$1"; }
SWEEP_WM=$(hf jepa/smwm-c3/model.pt); SWEEP_POLICY=$(hf policy/df-smwm-c1-sigma04/policy.pt); export SWEEP_WM SWEEP_POLICY
MAP=$(python gpu_probe.py | tee /dev/stderr | sed -n 's/^EGL_MAP //p')
EGL=$(python -c "import json,sys; print(next(iter(json.loads(sys.argv[1]).values())))" "$MAP")
export MUJOCO_EGL_DEVICE_ID=$EGL
echo "egl=$EGL gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
