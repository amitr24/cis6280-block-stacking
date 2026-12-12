#!/usr/bin/env bash
# Run once on nlpgpu-login:   bash ~/nlpgpu/setup_env.sh
# Puts everything on /mnt/nlpgpu-io1 (home quota is only 17 GB): venv, official checkout,
# Hugging Face cache, frozen checkpoints, hand assets. Safe to re-run.
set -euo pipefail
BASE=/mnt/nlpgpu-io1/data/$USER/cis6280
mkdir -p "$BASE"/{hf_cache,runs,logs,tmp}
export HF_HOME=$BASE/hf_cache HF_HUB_DISABLE_XET=1 PIP_CACHE_DIR=$BASE/tmp/pip TMPDIR=$BASE/tmp

echo "== official checkout"
ROOT=$BASE/cis6280-final-project
[ -d "$ROOT/.git" ] || git clone https://github.com/GMLR-Penn/cis6280-final-project.git "$ROOT"
git -C "$ROOT" rev-parse HEAD

echo "== venv ($(python3 --version))"
[ -x "$BASE/venv/bin/python" ] || python3 -m venv "$BASE/venv"
. "$BASE/venv/bin/activate"
python -m pip install -q --upgrade pip
if [ -f "$ROOT/requirements-worldmodel-lock.txt" ]; then
    python -m pip install -q -r "$ROOT/requirements-worldmodel-lock.txt"
else
    python -m pip install -q "$ROOT[worldmodel]"
fi
python -m pip install -q nbconvert nbclient ipykernel pandas

echo "== hand assets"
cd "$ROOT"
[ -f assets/sharpa/wave_01/right_sharpa_wave/right_sharpa_wave.xml ] || python scripts/fetch_assets.py

echo "== frozen checkpoints and goals"
python - <<'PY'
from huggingface_hub import hf_hub_download
M='YongYong/cis6280-stack-world-models-v2'; D='YongYong/cis6280-stack-datasets-v2'
print(hf_hub_download(M,'jepa/smwm-c3/model.pt'))
print(hf_hub_download(M,'policy/df-smwm-c1-sigma04/policy.pt'))
print(hf_hub_download(D,'goals/scripted-val300-every80/goals.npz',repo_type='dataset'))
PY

echo "== copy notebook + handoff"
cp -n ~/cis6280_multigpu_minimal_screen.ipynb ~/CIS6280_EXPERIMENT_HANDOFF.md "$BASE"/ 2>/dev/null || true
cp ~/nlpgpu/*.py ~/nlpgpu/*.sbatch ~/nlpgpu/common_env.sh "$BASE"/
python -c "import torch, mujoco, numpy, pandas, nbconvert; print('torch', torch.__version__, 'cuda build', torch.version.cuda, '| mujoco', mujoco.__version__, '| numpy', numpy.__version__)"
du -sh "$BASE"/venv "$BASE"/hf_cache
echo "SETUP OK  base=$BASE"
