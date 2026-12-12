#!/bin/bash
# Print the round 2 results so far. Login node, no GPU needed.
B=/mnt/nlpgpu-io1/data/$USER/cis6280
SWEEP_OUT=$B/runs/plan2 "$B/venv/bin/python" "$B/plan2/run.py" report
