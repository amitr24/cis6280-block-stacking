#!/bin/bash
# Queue the prep job, then the 8 workers, which start only if prep succeeds.
set -euo pipefail
cd /mnt/nlpgpu-io1/data/$USER/cis6280
[ -f policy.pt ] || echo "NOTE: policy.pt not found, the 8 own_* configs will be skipped"
P=$(sbatch --parsable sweep/prep.sbatch)
S=$(sbatch --parsable --dependency=afterok:$P --kill-on-invalid-dep=yes sweep/sweep.sbatch)
echo "prep job $P, sweep workers $S (start after prep succeeds)"
