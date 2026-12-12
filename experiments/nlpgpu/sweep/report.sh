#!/bin/bash
# Print the sweep results so far. Runs on the login node, no GPU needed.
B=/mnt/nlpgpu-io1/data/$USER/cis6280
SWEEP_OUT=$B/runs/sweep1 "$B/venv/bin/python" "$B/sweep/sweep.py" report
