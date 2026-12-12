#!/usr/bin/env bash
# Run in Cloud Shell (it has internet; the VM doesn't). Puts everything training needs into a
# Cloud Storage bucket the VM can read: the code, Python wheels for the VM's Python, and the
# ~13 GB pre-encoded training data (streamed from Hugging Face straight into the bucket).
#   bash make_kit.sh gs://YOUR-BUCKET 3.10      # second argument: the VM's `python3 --version` (major.minor)
# Safe to re-run: finished pieces are skipped.
set -euo pipefail
BUCKET=${1:?usage: make_kit.sh gs://BUCKET PYTHON_VERSION}; PYVER=${2:?usage: make_kit.sh gs://BUCKET PYTHON_VERSION}
BUCKET=${BUCKET%/}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
exists() { gcloud storage ls "$1" > /dev/null 2>&1; }

echo "== bucket $BUCKET"
exists "$BUCKET" || gcloud storage buckets create "$BUCKET" --location=us-east4 --uniform-bucket-level-access

echo "== code (committed HEAD of $REPO)"
git -C "$REPO" archive --format=tar.gz -o "$TMP/code.tar.gz" HEAD
git -C "$REPO" rev-parse --short HEAD > "$TMP/code-commit.txt"
gcloud storage cp "$TMP/code.tar.gz" "$TMP/code-commit.txt" "$BUCKET/kit/"

echo "== Python wheels for Python $PYVER (torch + numpy and their dependencies, ~3-4 GB)"
if ! exists "$BUCKET/kit/wheels-$PYVER/.done"; then
    python3 -m pip download -q --only-binary=:all: --python-version "$PYVER" --implementation cp \
        --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux2014_x86_64 \
        --platform any -d "$TMP/wheels" "torch>=2.6,<2.15" numpy
    ls "$TMP/wheels" | sed 's/^/   /'
    gcloud storage cp "$TMP/wheels/*" "$BUCKET/kit/wheels-$PYVER/"
    rm -rf "$TMP/wheels"
    echo ok | gcloud storage cp - "$BUCKET/kit/wheels-$PYVER/.done"
fi

echo "== training data: Hugging Face -> bucket (streamed, ~13 GB; about 10-30 min)"
python3 -m pip install -q --user "huggingface_hub>=0.26"
python3 - "$BUCKET" <<'PY'
import subprocess, sys
from huggingface_hub import HfApi
bucket, repo = sys.argv[1], "YongYong/cis6280-stack-datasets-v2"
files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset")
         if f.startswith(("derived/jepa-cache-4cube-20k/", "derived/latents-smwm-c3/"))]
print(len(files), "files")
for f in files:
    dest = f"{bucket}/{f}"
    if subprocess.run(["gcloud", "storage", "ls", dest], capture_output=True).returncode == 0:
        continue
    print("  ", f, flush=True)
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{f}"
    curl = subprocess.Popen(["curl", "-sSLf", "--retry", "5", url], stdout=subprocess.PIPE)
    up = subprocess.run(["gcloud", "storage", "cp", "-", dest + ".partial"], stdin=curl.stdout)
    curl.stdout.close()
    if curl.wait() != 0 or up.returncode != 0:
        sys.exit(f"failed: {f} (re-run the script to retry)")
    subprocess.run(["gcloud", "storage", "mv", dest + ".partial", dest], check=True)
PY
echo ok | gcloud storage cp - "$BUCKET/derived/.done"
echo "kit ready in $BUCKET. Next, on the VM: bash install_kit.sh $BUCKET"
