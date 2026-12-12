#!/bin/bash
# Queue round 2: prep first, then 8 workers that start only if prep succeeds.
set -euo pipefail
cd /mnt/nlpgpu-io1/data/$USER/cis6280
[ -d sweep-repo ] && [ -f sweep/sweep.py ] || { echo "round 1 files are missing"; exit 1; }
P=$(sbatch --parsable plan2/prep.sbatch)
S=$(sbatch --parsable --dependency=afterok:$P --kill-on-invalid-dep=yes plan2/work.sbatch)
echo "prep job $P, workers $S (start after prep succeeds)"
