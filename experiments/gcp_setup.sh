#!/usr/bin/env bash
# One-time setup of a GCP GPU VM (Debian/Ubuntu with NVIDIA drivers, e.g. a Deep Learning VM image).
# Run from the repo root:  bash experiments/gcp_setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== machine"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || { echo "No NVIDIA driver: use a GPU image or install drivers first"; exit 1; }
echo "cores: $(nproc)  RAM: $(free -g | awk '/Mem:/{print $2}') GB  free disk here: $(df -BG --output=avail . | tail -1)"

echo "== system packages (rendering, video, tmux)"
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3-dev git tmux ffmpeg \
    libgl1 libegl1 libglvnd0 libgles2 libglib2.0-0 libegl-mesa0
if [ ! -e /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]; then
    sudo mkdir -p /usr/share/glvnd/egl_vendor.d
    echo '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}' \
        | sudo tee /usr/share/glvnd/egl_vendor.d/10_nvidia.json > /dev/null
fi

echo "== python environment (.venv)"
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements-worldmodel-lock.txt
pip install -q -e . --no-deps
pip install -q matplotlib
# The default PyPI torch wheel needs a recent NVIDIA driver; with an older driver, use a CUDA 12.6 build.
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "torch can't see the GPU with this driver; installing the CUDA 12.6 build of torch"
    pip install -q --force-reinstall "torch==$(python -c 'import torch; print(torch.__version__.split("+")[0])')" \
        --index-url https://download.pytorch.org/whl/cu126 \
      || pip install -q --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126
fi
[ -f assets/sharpa/wave_01/right_sharpa_wave/right_sharpa_wave.xml ] || python scripts/fetch_assets.py

echo "== GPU + rendering check"
MUJOCO_GL=egl python - <<'EOF'
import torch, mujoco
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())
m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><light pos='0 0 1'/><geom size='.1'/></worldbody></mujoco>")
r = mujoco.Renderer(m, 64, 64); r.update_scene(mujoco.MjData(m)); r.render()
print("EGL rendering OK")
EOF
echo "setup done. Next: . .venv/bin/activate && python experiments/final_runs.py setup"
