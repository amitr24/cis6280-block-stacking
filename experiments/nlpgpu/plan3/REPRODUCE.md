# Reproduce the planning results

See the [35-scene compute curve and component ablation](../../results/compute-ablation-35/README.md) for the candidate-count and gradient-width sweep.

See [the completed 900-episode comparisons and method description](../../results/benchmark-900/README.md) for the demo-trained release planner and adaptive gradients.

Start with **plain c128**. It uses the frozen TA diffusion policy to propose 128
trajectories and the frozen JEPA to rank them by alpha50 (half terminal distance,
half best distance). It executes the first five-action block, then replans.

| Completed evaluation | Mean peak boxes | Compute vs. its matched baseline |
| --- | ---: | ---: |
| c64, earlier 75-scene draw | 1.560 vs. baseline 1.351 | 1.22× |
| c128, later 75-scene draw | 1.760 vs. baseline 1.333 | 1.67× |
| c128, eight-scene stall-fix screen | 2.083 vs. baseline 1.333 | 1.65× |
| Gradient c128, separate eight-scene screen | 1.792 vs. plain c128 1.500 | 1.90× |

Each scene uses policy seeds 0, 2, and 3. Compare planners within the same draw.
The 2.083 score comes from 24 episodes per planner. The larger paired c128 score
is 1.760. CSVs for the [225 c64 episodes](../../results/teammate-comparison/c64-reference-225.csv)
and [96 stall-fix episodes](../../results/teammate-comparison/c128-stall-fixes-96.csv)
are in the repository. The locked draws and frozen asset hashes are in
[`repro/`](repro/). Use the original run manifest and checkout for bitwise
reproduction. This checkout also contains subsequent experiments and a locally
tested selection fast path whose GPU timing has yet to be measured.

## Run the 75-scene c128 comparison

On the NLP cluster, clone into your own checkout and prepare the Linux evaluation
environment and assets from the [TA planning instructions](../../../assignment/planning/README.md).
Point the variables below at the downloaded release files. `sha256sum` should
match `repro/c128-quarter.json`.

```bash
export PLAN3_REPO="$PWD"
export PLAN3_PYTHON="$(command -v python)"
export PLAN3_OUT="$PWD/runs/reproduce-c128-75"
POLICY=/path/to/checkpoints/policy/df-smwm-c1-sigma04/policy.pt
WM=/path/to/checkpoints/jepa/smwm-c3/model.pt
GOALS=/path/to/dataset/goals/scripted-val300-every80/goals.npz
P=experiments/nlpgpu/plan3
sha256sum "$POLICY" "$WM" "$GOALS"

"$PLAN3_PYTHON" -m experiments.nlpgpu.plan3.run init --phase benchmark_sample \
  --policy "$POLICY" --world-model "$WM" --goals "$GOALS" \
  --scenes "$P/repro/c128-quarter-scenes.json" \
  --used-scenes "$P/repro/c128-quarter-exclusions.json" \
  --configs baseline alpha50_c128 --shards 8 --gpu-name 'NVIDIA RTX A6000' \
  --out "$PLAN3_OUT"
smoke=$(PLAN3_MODE=smoke sbatch --parsable --constraint=48GBgpu --time=00:20:00 "$P/work.sbatch")
PLAN3_MODE=work sbatch --dependency="afterok:$smoke" --kill-on-invalid-dep=yes \
  --constraint=48GBgpu --array=0-7 --time=03:00:00 "$P/work.sbatch"
```

After the workers finish, run:

```bash
"$PLAN3_PYTHON" -m experiments.nlpgpu.plan3.run report --out "$PLAN3_OUT"
```

Confirm `n == expected == 225` and `paired_scenes == 75` in `summary.csv`. The
report includes the paired gain and A6000 mean `agent_s` ratio. Resume unfinished
work by resubmitting the worker array with the same checkout, assets, and output
directory. Run the TA evaluator through `run.py`, which dispatches the custom
planner and calls the original `assignment/training/planning/evaluate.py`
`run_episode` function for every episode.

## Extend the experiments

- Planner presets live in `configs.py`. Start with `alpha50_c128`, and keep it
  as a control when trying new scoring or refinement. Freeze a checkout per run.
- `alpha_refine.sbatch`, `alpha_grad75.sbatch`, `placement_refine.sbatch`, and
  `overnight.sbatch` document the cluster launch chain. Their paths refer to the
  original cluster experiment tree. Use your own checkout and output path when
  submitting new runs from them. The overnight launcher evaluates one selected
  planner and the official baseline on all 300 scenes, giving 900 episodes each.
- Probe variants require the corresponding probe checkpoint. Use the archived
  `runs/plan3-labels` and the screen exclusions with
  `python -m experiments.nlpgpu.plan3.linear_probe LABEL_DIR SCREEN_MANIFEST LINEAR_PROBE_PT`.
  The release probe trains with
  `python -m experiments.nlpgpu.plan3.release_probe LABEL_DIR LINEAR_PROBE_JSON RELEASE_PROBE_PT`.
  The online planner reads observations and frozen model predictions. The archive
  contains evaluator-side labels used during offline probe fitting.
- See [the handoff](../../../CIS6280_EXPERIMENT_HANDOFF.md) for job IDs, archived
  checkout names, and the latest provisional results. Keep the supplied release
  policy, world model, goals, and horizon fixed when comparing with the TA baseline.
