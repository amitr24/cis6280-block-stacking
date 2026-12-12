# Sourced by the sweep jobs. Own copy of the course repo, so nothing here touches earlier runs.
set -euo pipefail
. /mnt/nlpgpu-io1/data/$USER/cis6280/common_env.sh
cd "$BASE"
export SWEEP_REPO=$BASE/sweep-repo SWEEP_OUT=$BASE/runs/sweep1
export SWEEP_GOALS=$BASE/runs/sweep1/goals/goals.npz SWEEP_OWN_POLICY=$BASE/policy.pt
export PYTHONPATH=$SWEEP_REPO
mkdir -p "$SWEEP_OUT"
hf() { python -c "import sys; from huggingface_hub import hf_hub_download as d; print(d('YongYong/cis6280-stack-world-models-v2', sys.argv[1]))" "$1"; }
SWEEP_WM=$(hf jepa/smwm-c3/model.pt); SWEEP_POLICY=$(hf policy/df-smwm-c1-sigma04/policy.pt); export SWEEP_WM SWEEP_POLICY
MAP=$(python gpu_probe.py | tee /dev/stderr | sed -n 's/^EGL_MAP //p')
EGL=$(python -c "import json,sys; print(next(iter(json.loads(sys.argv[1]).values())))" "$MAP")
export MUJOCO_EGL_DEVICE_ID=$EGL
echo "egl=$EGL gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) own_policy=$([ -f "$SWEEP_OWN_POLICY" ] && echo yes || echo NO)"
