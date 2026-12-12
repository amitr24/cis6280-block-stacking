# Round 3: frozen-model scoring experiments

The official episode loop, task, horizon (1795), action block (5), generation horizon
(16), execution interval (1), released policy, world model and supplied goals stay fixed.
The planner reads images, supplied goal images, its own commands and RNG only.
Old experiments remain intact. No new learned value network is used.

## Decisions after independent review

Existing evidence does not establish that trajectory scoring is the dominant bottleneck.
Historical advanced planners also changed action clipping and duplicated rollouts. This
round separates those effects before interpreting a gain as a better objective.

Default screen: baseline, alpha50, skip48, skip_alpha, sustain2, sustain4,
multi_horizon, multi_horizon_alpha, gated_lookahead, terminal32, consensus32,
clip_only, alpha50_legacy, skip48_legacy. This is 14 x 20 x 3 = 840 episodes.
All except the named 32-candidate methods use 16 candidates. Default methods predict
the original samples, exactly as the official planner does; `_legacy` methods clip
before prediction. `clip_only` isolates clipping. Historical alpha50 means
`alpha50_legacy` here. Retain both alpha variants during confirmation.

Given squared raw latent distances d at predicted blocks 1..16:

| Method | Cost / interpretation |
|---|---|
| baseline | d16; actual uninstrumented official GoalPlanningAgent |
| alpha50 | .5 d16 + .5 min(d) |
| sustainK | .5 d16 + .5 min of all K-block rolling means, K=2 or 4 |
| multi_horizon | .2 d4 + .3 d8 + .3 d12 + .2 d16 |
| multi_horizon_alpha | .5 multi_horizon + .5 min(d) |
| skip48 | Advance after 48 decisions without goal-index advancement; no extra skip if natural advancement occurs on that decision |
| skip48_legacy | Original skip counter and double-advance-at-deadline behavior, with pre-rollout clipping |
| gated_lookahead | alpha50 minus at most .25 current-goal-gap; reward next-goal improvement only strictly after a prediction comes within .25 current-goal-gap |
| consensus32 | .5 own terminal score + .5 mean score of 3 nearest other prefixes; compare terminal32 to isolate consensus |

Consensus distance uses the first four blocks of standardized feasible actions, not
the unexecuted suffix. It selects an existing action sequence and never executes an
unscored average. Neighbors may still be distant: this is smoothing, not calibrated
uncertainty or evidence of model correctness.

Available but excluded from initial selection: skip_sustain, skip_multi_alpha,
skip_alpha32, consensus_skip_alpha, context_risk. Test combinations only after
component evidence; consensus_skip_alpha needs skip_alpha32 as its matched control.
Context risk uses the worse of full-real-history and current-frame-only alpha scores.
It intentionally adds one distinct rollout after history fills. It measures context
sensitivity, including positional/distribution effects, not an independent ensemble.

Defer adaptive_horizon: after each replanning step, long predicted suffixes are
counterfactual. Comparing them to later observations is not a valid model-error
estimate unless the complete intervening executed action prefix matches. One-step
error alone does not identify reliability at blocks 4/8/12/16. No mislabeled adaptive
preset is provided. Defer learned values pending course permission; TTG trained only
on successful runs is conditional on success, and final count differs from peak count.

## Diagnostics and inference

Each ordinary advanced decision performs one policy sample and one world-model
rollout; all scoring terms reuse that tensor. Optional context risk performs two
distinct-context rollouts, not a repeated call on unchanged inputs. Diagnostics
record proposed saturation, deployed saturation, skips, invalid candidates, and
selected one-step residual sums/counts. Residuals are model-error eligible only if
the predicted first block equals the deployed action (no raw clipping mismatch).
Other residuals are labeled deployment discrepancies. Nothing reads evaluator box
counts into the planner. The last action has no subsequent frame/residual.

Agent time includes all diagnostic overhead and GPU synchronizations induced by it.
The baseline is uninstrumented. Ratios are therefore conservative for advanced
methods. Do not compare new timing to historical duplicated-rollout timing.

Reports give 0..4 peak-count distributions, threshold rates, conditional progression
P(peak>=k+1 | peak>=k), evaluator failure indicators, agent_s, and paired differences
against baseline and both alpha controls. `final_below_peak` is a proxy from available
evaluator counts, not a validated collapse classifier. Detailed physical failure
classification requires offline review; no scene reconstruction enters the agent.

Bootstrap 10,000 times over scenes, after averaging the three seed differences inside
each scene. Only complete triplets contribute. Partial descriptive means are labeled
by n/expected; they never qualify for promotion. Intervals after selection are
exploratory, not multiplicity-adjusted. The final 300 scenes are development-exposed,
not an untouched test set.

## Cluster procedure

Work from an isolated checkout, with the existing hand assets and activated cluster
environment. Copy `assignment/` from this validated checkout and
`experiments/nlpgpu/plan3/` plus `experiments/nlpgpu/gpu_probe.py`. Do not overlay an
active prior experiment. The local policy.pt is not the released planning policy;
use the frozen release path recorded by the audit.

```bash
cd "$PLAN3_REPO"
python -m unittest experiments.nlpgpu.plan3.test_plan3 -v
python -m experiments.nlpgpu.plan3.audit_cluster --base "$BASE" --out "$BASE/runs/plan3-audit"
python -m experiments.nlpgpu.plan3.prepare_scenes \
  --goals "$GOALS" --used-scenes "$BASE/runs/plan3-audit/used_prior.json" \
  --out "$BASE/runs/plan3-scenes"
python -m experiments.nlpgpu.plan3.run init --phase screen \
  --policy "$POLICY" --world-model "$WM" --goals "$GOALS" \
  --scenes "$BASE/runs/plan3-scenes/screen.json" \
  --used-scenes "$BASE/runs/plan3-scenes/used_screen.json" \
  --gpu-name 'NVIDIA RTX A6000' --shards 4 --out "$BASE/runs/plan3-screen"
export PLAN3_OUT="$BASE/runs/plan3-screen" PLAN3_PYTHON="$BASE/venv/bin/python"
export PLAN3_MODE=smoke
SMOKE=$(sbatch --parsable --constraint=48GBgpu --time=02:00:00 \
  --output="$BASE/logs/plan3-smoke-%j.out" experiments/nlpgpu/plan3/work.sbatch)
export PLAN3_MODE=work
WORK=$(sbatch --parsable --dependency=afterok:"$SMOKE" --kill-on-invalid-dep=yes \
  --constraint=48GBgpu --array=0-3 \
  --output="$BASE/logs/plan3-screen-%A_%a.out" experiments/nlpgpu/plan3/work.sbatch)
```

Use only scheduler-assigned GPUs. The existing probe verifies CUDA/EGL UUID mapping
and test renders; UUID/MIG identifiers need a compatible probe rather than guessed
numeric indices. One worker per GPU; four fixed shards, retained throughout all stages.
Current sbatch defaults p_nlp/account p_nlp come from the existing project scripts;
verify against the actual allocation. The 48GBgpu constraint was inspected on this
cluster; the runtime also enforces exact GPU model and rejects mixed software stacks.
Set CUBLAS_WORKSPACE_CONFIG before CUDA initialization (the launcher does this).

Smoke runs exact action/terminal-score equality against the official implementation
with real weights on supplied frames; baseline and alpha50 get full episodes on an
already-used scene, other configurations get 400-step compatibility pilots. These
pilot results never enter screen summaries. A failed smoke blocks dependent workers.

Checkpointing is atomic per episode; immutable manifest hashes cover all assignment
Python, round-3 Python/launch scripts, the GPU probe, policy, world model and frozen goals. Failures get three
attempts and remain missing if unresolved. A rerun of the same shard automatically
skips valid completed episodes, retries missing ones and preserves all failure logs.
Linux flock prevents concurrent ownership and releases on process death; the shared
filesystem must support flock. No lease expiry can steal a slow episode. Slurm
requeue is enabled; resubmit the identical array for timeout/failure, not a new run
directory. Changing code, input artifacts, shards or GPU requires a new manifest.

After the screen finishes successfully:

```bash
python -m experiments.nlpgpu.plan3.run promote --out "$BASE/runs/plan3-screen"
# Read promoted.json. Its exact configs are required for confirm --configs below.
python -m experiments.nlpgpu.plan3.run init --phase confirm \
  --parent-out "$BASE/runs/plan3-screen" --configs baseline alpha50 alpha50_legacy SELECTED_NAMES \
  --policy "$POLICY" --world-model "$WM" --goals "$GOALS" \
  --scenes "$BASE/runs/plan3-scenes/confirm.json" \
  --used-scenes "$BASE/runs/plan3-scenes/used_confirm.json" \
  --gpu-name 'NVIDIA RTX A6000' --shards 4 --out "$BASE/runs/plan3-confirm"
# Set PLAN3_OUT to that directory; repeat smoke and 4-worker submissions.
```

Promotion is fixed: complete screen only, positive paired gain versus baseline,
ratio-of-paired-mean agent_s <=3, top three methods by paired gain (ties: time then
name), plus all three controls. The winner can still be noise; require confirmation
and inspect clipping contrasts before naming a new best method.

Scaling uses the same 50 confirmation scenes, one selected confirmed objective at
16/32/64 candidates, and fixed 16-candidate baseline/alpha controls. Initialize with
`--phase scaling --parent-out CONFIRM --scale-method WINNER --configs baseline
alpha50 alpha50_legacy WINNER` (omit WINNER if it duplicates a control), all artifact/GPU arguments as above, and the
confirmation scene JSON. Duplicate controls at 16 are not rerun under an alias.
This is a descriptive compute curve on reused scenes, not fresh confirmation.

Final init uses `--phase final --parent-out SCALING`, an exact list of the official 300 val scene seeds
starting from 100000, and baseline/both alpha controls/selected method. Every config
gets all 900 episodes; the denominator remains official baseline16 on the same GPU
and worker layout. The supplied official `run_episode` is used unchanged. Report
published 1.27 policy and 1.41 planning references separately from measured controls.
Do not claim 1.71 or 2.0 until full results support it. Honor the December 14 deadline:
estimate remaining runtime from completed episodes before launching later stages.

```bash
python -m experiments.nlpgpu.plan3.run report --out "$PLAN3_OUT"
```

Archive manifests, selection/audit files, episode JSON, failure attempts, smoke and
parity JSON, summary.json/CSV, sbatch logs, exact source bundle and environment.
No GPU score or compute ratio has been inferred from the CPU tests.

## Automatic stage continuation

`advance.sbatch` is a CPU-only scheduler dependency job. After all four parent workers
succeed, it requires complete coverage, writes reports, selects by the fixed rule,
creates the next immutable manifest, then submits a smoke test, four workers and
another continuation job. Screen -> confirmation -> scaling -> final -> report.
Confirmation/scaling select the largest complete paired gain within 3x, breaking
ties by time then name; baseline remains an eligible fallback. This is empirical
selection, not a claim of statistical significance. Scaling uses one winner at
16/32/64; final can import the exact winning scaled configuration from its parent.
Every final configuration retains the full 900 episodes. Failure blocks downstream
jobs; do not manually bypass a failed dependency without inspecting the logs.

For an existing worker array, queue continuation once (not twice):

```bash
export PLAN3_BASE="$BASE"
sbatch --dependency=afterok:WORKER_ARRAY_JOB_ID --kill-on-invalid-dep=yes \
  --output="$BASE/logs/plan3-advance-%j.out" experiments/nlpgpu/plan3/advance.sbatch
```

The live production paths are `plan3-r1-repo` and `runs/plan3-screen-r1` under the
cluster base. Initial production jobs: smoke 184982, screen 184983, continuation
184984. The earlier 184979 job is a preserved preflight; pending array 184980 was
canceled before it ran, to finalize scaled-configuration import and continuation.
Do not edit Python/launch scripts in a running checkout. Follow `next_stage.json`
and `selected.json` for later job IDs and decisions. Queue/runtime estimates remain
uncertain; check the December 14 deadline as results accumulate.
