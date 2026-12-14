#!/usr/bin/env bash
# Run from the repository root. Inputs must be the three existing frozen artifacts.
set -euo pipefail
: "${POLICY:?Path to TA policy.pt}" "${WORLD_MODEL:?Path to TA model.pt}" "${GOALS:?Path to validation goals.npz}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl MUJOCO_GL=egl
python - "$POLICY" "$WORLD_MODEL" "$GOALS" <<'PY'
import hashlib, sys
from pathlib import Path
checks = [
    (sys.argv[1], "8e1e0cea81ab55d0b2223ea28fa70c429227522f2543b98c43f3ae05048788f3"),
    (sys.argv[2], "26590118c9cb38e6af88248a3379c6622c89160d605d68e7d48f586527e821aa"),
    (sys.argv[3], "806baf20fe85e4e48a071e97625624ac704a4cb5c1b1a2a98f6384ab134fa965"),
    ("experiments/official/linear_probe.pt", "c525cca4afd89180269bf410936067a36f8dcc6bc09ae0f6dfd3506cd91dc321"),
    ("experiments/official/release_probe.pt", "fad442f3871bf12a922b4514c8f1bf323f94ed5994418e8381a6559a40d2b910"),
]
for path, expected in checks:
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise SystemExit(f"Wrong validation input: {path}")
PY
python -m assignment.training.planning.evaluate "$POLICY" \
  --world-model "$WORLD_MODEL" --kind goal --goals "$GOALS" \
  --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
  --configs "$(cat experiments/official/config.json)" \
  --gpus "${GPUS:-0}" --workers "${WORKERS:-1}" --out-dir "${OUT:-official-validation}"
