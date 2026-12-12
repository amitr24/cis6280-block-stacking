#!/usr/bin/env bash
# Run on the VM (no internet needed; it reads the bucket made by make_kit.sh through Google's private access).
#   bash install_kit.sh gs://YOUR-BUCKET
# Installs into your home folder without pip, sudo or a venv: wheels are unpacked into ~/cis6280-pylib,
# the code into ~/cis6280-block-stacking, the data into ~/cis6280-final/dataset. Safe to re-run.
set -euo pipefail
BUCKET=${1:?usage: install_kit.sh gs://BUCKET}; BUCKET=${BUCKET%/}
PYVER=$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
CODE=~/cis6280-block-stacking; LIB=~/cis6280-pylib; DATA=~/cis6280-final/dataset

if [ -z "$(gcloud auth list --filter=status:ACTIVE --format='value(account)' 2>/dev/null)" ]; then
    echo "Sign in first:  gcloud auth login --no-launch-browser   (open the link on your computer, paste the code back)"
    exit 1
fi
gcloud storage ls "$BUCKET/kit/wheels-$PYVER/.done" > /dev/null 2>&1 \
    || { echo "No wheels for Python $PYVER in $BUCKET: run make_kit.sh with $PYVER in Cloud Shell"; exit 1; }

echo "== code"
mkdir -p "$CODE" && gcloud storage cp "$BUCKET/kit/code.tar.gz" "$BUCKET/kit/code-commit.txt" /tmp/
tar xzf /tmp/code.tar.gz -C "$CODE" && echo "   commit $(cat /tmp/code-commit.txt)"

echo "== Python packages (unpacking wheels)"
if [ ! -f "$LIB/.done-$PYVER" ]; then
    mkdir -p /tmp/wheels "$LIB"
    gcloud storage cp "$BUCKET/kit/wheels-$PYVER/*.whl" /tmp/wheels/
    for w in /tmp/wheels/*.whl; do python3 -m zipfile -e "$w" "$LIB"; done
    for d in "$LIB"/*.data; do               # wheel .data/{purelib,platlib} -> site dir
        [ -d "$d" ] || continue
        for sub in purelib platlib; do [ -d "$d/$sub" ] && cp -r "$d/$sub/." "$LIB/"; done
        rm -rf "$d"
    done
    rm -rf /tmp/wheels; touch "$LIB/.done-$PYVER"
fi

echo "== training data (~13 GB)"
mkdir -p "$DATA/derived"
gcloud storage cp -r -n "$BUCKET/derived/jepa-cache-4cube-20k" "$BUCKET/derived/latents-smwm-c3" "$DATA/derived/"

cat > ~/cis6280-env.sh <<ENV
export PYTHONPATH=$LIB:$CODE
export PYTHONUNBUFFERED=1
cd $CODE
ENV
. ~/cis6280-env.sh
python3 - <<'PY'
import torch, numpy
print("torch", torch.__version__, "| numpy", numpy.__version__, "| CUDA:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
x = torch.randn(512, 512, device="cuda", dtype=torch.float16); print("GPU matmul OK:", float((x @ x).float().abs().mean()) > 0)
PY
echo "installed. In every new shell: . ~/cis6280-env.sh"
