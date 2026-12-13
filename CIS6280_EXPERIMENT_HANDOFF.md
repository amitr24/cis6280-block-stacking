# CIS 6280 planner experiments — Claude / ChatGPT handoff

## Focused hybrid follow-up (prepared locally; NOT launched)

Completed sample75 CSV supplied by Amit: 75 scenes × seeds 0/2/3,
225 episodes each. Baseline 1.3511, alpha50_c64 1.5600; paired gain
0.2089, scene-bootstrap 95% interval [0.0622, 0.3600]. Mean agent_s
51.488 versus 62.6671, ratio 1.2171. Target 2.00 remains unmet.

Approved follow-up: baseline, alpha50_c64, alpha50_c128, sustain2_c64,
lookahead_c64 on 12 unused scenes × three seeds (180 episodes total).
Sustain uses half terminal distance and half best two-block mean distance;
lookahead retains alpha50 and adds the existing bounded, temporally ordered
next-goal reward at weight 0.25. All challengers clip before prediction,
retain 16-block horizon, and execute one block. Scoring hybrids reuse one
batched rollout. These are placement proxies, not physical success detectors.

Launch from an isolated checkout at $B/plan3-hybrid-repo with:
`sbatch experiments/nlpgpu/plan3/hybrid.sbatch`.
The launcher audits recorded exposures, chooses unused reserved confirmation
scenes, requires existing frozen goals, initializes an immutable manifest,
gates eight workers on GPU smoke success, and schedules a report. It uses
the existing `regrasp` phase solely for its 12-scene baseline/c64 control
contract; none of these configurations activates regrasp. Output:
`$B/runs/plan3-hybrid`. Do not run another scene selector concurrently.
If fewer than 12 eligible scenes remain, stop rather than generate goals or
silently reuse scenes. Rank against c64, inspect >=2/3/4 rates and paired CIs,
and enforce <=3x baseline time. Confirm one winner on fresh scenes before
claiming improvement. Local existing contract suite: 20 tests passed.
SSH hostname resolution failed locally; no GPU run or new score is claimed.

## Objective

**Latest target clarification from Amit: achieve 2.00 mean peak boxes on the
official 300-scene × three-seed evaluation within 3× baseline mean agent_s.
The 1.71 value is the previously supplied grading threshold. This clarification
supersedes earlier descriptions of 2.00 as an aspirational target.**
Maximize mean peak boxes stacked using the frozen official JEPA and diffusion policy. First screen eight qualitatively different planners; expand after evidence. Do not alter model weights, goals, official evaluator metrics, horizon, or task. Do not use privileged simulator state or scene-seed reconstruction in the agent. Research experiments may exceed 3x baseline agent_s; official Performance and bonus eligibility require <=3x on the same GPU.

## Artifacts
- cis6280_multigpu_minimal_screen.ipynb — source of truth for this screen, all 97 presets available, 8 selected.
- Official upstream: https://github.com/GMLR-Penn/cis6280-final-project
- Prior toy results were not official; do not report them as real.

## Claude: launch checklist
1. Obtain an allocation of at least 4 A6000 GPUs on **one node**, with sufficient CPU cores/RAM for MuJoCo workers. Confirm the exact scheduler and assigned GPU IDs; do not use GPUs outside allocation. If multiple nodes, shard distinct manifests/output directories and merge only after verifying matching code, scenes and config.
2. Inspect notebook, validate imports, check official repository revision and checkpoint download availability. Use an appropriate Linux environment, EGL rendering, installed hand assets, and the provided frozen checkpoints. Run a single actual baseline and one advanced episode before committing the whole job. Preserve the exact official evaluator; only the agent dispatch changes.
3. Set environment variables:
   - CIS6280_ROOT=/absolute/path/to/official/checkout
   - CIS6280_OUT=/persistent/scratch/path/planner_cluster_screen
   - CIS6280_GPU_IDS=comma-separated **allocated numeric physical** GPU IDs, matching EGL indexing; verify CUDA_VISIBLE_DEVICES and scheduler mapping. Do not blindly use 0,1,2,3 if those are not allocated. If UUID/MIG or container remapping is used, adapt worker initialization after verifying device assignment and document it.
4. Run the notebook in the activated environment (e.g. `jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output executed_screen.ipynb cis6280_multigpu_minimal_screen.ipynb`). For Slurm, submit through the actual cluster's supported launcher, not an invented partition/account. Alternatively execute setup/config/runner cells in a plain Python driver and use the emitted screen_planners.py + manifest.json. Avoid simultaneous launches against the same output directory.
5. Default 3 scenes × policy seeds 0,2,3 × 8 configs = 72 episodes. Keep scene draw seed 2026. Jobs are queued across configurations and seeds, with one process per GPU. Checkpoints written per completed episode. Resume with the same output path, same code, GPU model and worker count; choose a new directory for incompatible changes. If process pool fails, retain reports, record error, restart missing episodes. Some GPU model loads occur when workers switch configs and are not included in official agent_s.
6. Run the result cell after completion. Save the notebook, manifests, raw individual JSON, grouped JSON, summary CSV, and logs. Do not mix T4 timing with A6000 timing. Use persistent filesystem. Optional official run is disabled by default.

## Configuration list
baseline; more_candidates_64; local_correlated; cem_medium; denoise_medium; beam4x8; cem_grad; quality_A.
All other configurations remain available in CONFIGS for follow-up; use evidence to select them.

## Findings log — append entries, do not overwrite prior findings
### Entry 0 — initial state
- T4 baseline (9 episodes, one worker assumed): seed batch wall times 16.43, 16.18, 15.31 minutes. These are preliminary timing observations, not A6000 compute ratios.
- A6000 screen: not run by ChatGPT. Notebook syntax checked; actual cluster compatibility and results not verified.
- Hypotheses: policy-guided exploration and iterative refinement may improve peak stacking; larger search may exploit model error; combined methods must be ablated.
- Next action: Claude launches paired screen, then shares results with ChatGPT.

### Entry template (append after each batch)
- Date/time:
- Agent (Claude / ChatGPT / Amit):
- Repo commit, planner code hash, run_id:
- GPU type/count, worker count, job ID, output path:
- Sampled scenes and policy seeds:
- Completed/failed/remaining episode counts:
- Exact launch command or manifest:
- Results: config | episodes | mean_max_placed | mean agent_s | ratio relative to same-hardware baseline | failure observations
- Issues / traceback / fixes (include changed files; never conceal):
- Interpretation (separate measured from conjecture):
- Next recommended runs:
- Links/paths to raw JSON and CSV:

### Summary for a new reader (Claude, 2026-12-12) — read this first
**Track and rules.** We are on the planning track: the released world model (`jepa/smwm-c3/model.pt`) and policy (`policy/df-smwm-c1-sigma04/policy.pt`) stay frozen, and we only change how the planner uses the model's predictions. Results named `own_*` below use our own retrained policy. They are training-track results and **cannot be entered on the planning track**; they are here for context only.

**Metric.** Mean peak boxes stacked per episode (`max_placed`, 0-4). An episode is 1,795 control steps = 359 decisions (one block = 5 steps). `ratio` = planner time (`agent_s`) relative to the official planner on the same GPU model; limit 3x. Published on 300 scenes x 3 seeds: 1.27 without planning, 1.41 with the official planner. Our target is > 2.00.

**Where we stand.** No planner tested so far clearly beats the official one. Best official-policy configs on fresh scenes: skip48 1.62 and alpha50 1.61 against a baseline of 1.46. Both confidence intervals include zero.

**What we believe, and how sure we are.**
1. Measured: reaching more subgoals does not stack more boxes. `win_f3` reached 99% of subgoals and scored 1.25; `tau100` reached 85% and scored 1.03.
2. Measured: replanning less often hurts. Executing 4 or 8 blocks per plan scored 0.80-1.10.
3. Measured: heavier search on the official objective did not help (CEM and gradient versions scored below baseline on 9 episodes each, at 6-13x the time).
4. Measured: random kicks, committing to a plan, or rewarding motion when progress stalls gave no clear gain.
5. Interpretation, not proven: the weak part is the planning objective (squared latent distance to one image of a scripted reference run), not the amount of search. Searching harder on a poor objective cannot fix it.
6. Reference point: in the released dataset the teacher that made the demonstrations, which sees the full simulator state, ends with 2.7 boxes on average when no noise is added (1,939 episodes). A mean of 2.0 from two camera views is therefore ambitious and not guaranteed.

### Entry 1 — 8-planner screen (job 184719)
- Agent: Claude (code), Amit (launch). GPU: 1 x RTX A6000. 3 scenes x seeds 0, 2, 3 = 9 episodes per config.
- Results: config | mean boxes | ratio
  - beam4x8 | 1.67 | 3.6x (over limit)
  - denoise_medium | 1.44 | 2.9x
  - local_correlated | 1.33 | 2.5x
  - more_candidates_64 | 1.33 | not captured
  - baseline | 1.11 | 1.0x
  - cem_grad | 0.89 | ~12.8x
  - cem_medium | 0.56 | 5.7x
  - quality_A | 0 boxes in the first 2 of 9 episodes | ~24x (remaining episodes not checked)
- Unchecked: more_candidates_64 and local_correlated had identical per-seed means.
- Interpretation: 9 episodes is too few to rank planners. Used only to choose what to confirm.

### Entry 2 — confirmation on 10 scenes (job 184798)
- 4 x 1 RTX A6000. 30 of 30 episodes per config, none failed.
- Scenes: 100035, 100038, 100069, 100258, 100492, 100967, 101260, 101573, 101647, 102085. Seeds 0, 2, 3.
- Results: config | mean boxes | ratio | gain vs baseline [95% CI, resampling scenes] | seeds 0/2/3
  - denoise_medium | 1.5 | 2.889x | +0.20 [-0.20, +0.57] | 1.8/1.5/1.2
  - beam4x4 | 1.4 | 3.436x (over limit) | +0.10 [-0.23, +0.47] | 1.7/1.4/1.1
  - local_correlated | 1.4 | 2.301x | +0.10 [-0.07, +0.30] | 1.6/1.0/1.6
  - baseline | 1.3 | 1.0x | n/a | 1.6/1.3/1.0
- Issue fixed: the first submission (184790) stopped on a `NameError` in our launcher, before any episode ran.
- Note: entries 1 and 2 together used 13 of the 300 benchmark scenes.

### Entry 3 — 37-config sweep (prep 184846, workers 184847)
- 8 x 1-GPU workers, every episode run through the official `run_episode` with only the agent swapped. 0 failed episodes.
- Scenes are validation scenes after the 300 benchmark ones (first seed 103242). Stage 1: 20 scenes x 3 seeds, all configs. Stage 2: 40 different scenes x 3 seeds, for the stage 1 leaders chosen by a rule fixed in advance.
- **Trust stage 2 over stage 1**: stage 1 leaders out of 37 are partly lucky.
- Stage 2 (1,127 of 1,200 episodes done when read, so last digits may move): config | n | mean boxes | >=2 boxes | 4 boxes | subgoals reached | ratio | gain vs the same policy's baseline [95% CI]
  - skip48 | 113 | 1.62 | 51% | 3% | 64% | 1.67x | +0.14 [-0.02, +0.29]
  - alpha50 | 114 | 1.61 | 50% | 2% | 42% | 1.66x | +0.14 [-0.04, +0.32]
  - adaptive | 112 | 1.57 | 47% | 4% | 55% | 1.67x | +0.09 [-0.06, +0.24]
  - motion48 | 113 | 1.57 | 49% | 3% | 41% | 1.67x | +0.08 [-0.07, +0.23]
  - denoise_s4 | 112 | 1.54 | 47% | 3% | 40% | 2.47x | +0.04 [-0.17, +0.25]
  - baseline | 114 | 1.46 | 47% | 1% | 39% | 1.00x | n/a
  - nearest | 113 | 1.45 | 40% | 4% | 53% | 1.65x | -0.02 [-0.22, +0.17]
  - training track only: own_denoise | 110 | 1.75 | 55% | 5% | 43% | 2.66x | +0.15 [-0.09, +0.39]
  - training track only: own_rand48 | 112 | 1.64 | 49% | 4% | 38% | 1.39x | +0.04 [-0.16, +0.23]
  - training track only: own_baseline | 114 | 1.58 | 50% | 1% | 40% | 1.00x | n/a
- Stage 1, official policy, 60 episodes each (mean boxes, ratio): alpha50 1.60, 1.64x; nearest 1.47, 1.63x; denoise_s4 1.42, 2.43x; baseline 1.40, 1.00x; skip48 1.38, 1.66x; motion48 1.37, 1.63x; adaptive 1.35, 1.63x; clip_only 1.35, 1.63x; rand24 1.35, 1.31x; win_b4f4 1.32, 1.63x; denoise_exec2 1.30, 1.37x; rand48 1.30, 1.33x; commit48 1.28, 1.49x; denoise_rand48 1.28, 2.23x; denoise_t50 1.27, 2.66x; win_f3 1.25, 1.63x; win_rand48 1.25, 1.33x; denoise 1.23, 2.72x; exec2 1.23, 0.84x; tau50 1.22, 1.65x; local 1.20, 2.30x; win_exec2_denoise 1.12, 1.33x; cand64_exec4 1.10, 0.48x; win_b4f4_lead2 1.08, 1.75x; denoise_exec4 1.05, 0.70x; exec4 1.05, 0.44x; tau100 1.03, 1.62x; win_exec4_cand64_denoise 0.85, 0.88x; exec8 0.80, 0.25x.
- What the names mean:
  - skip48: after 48 decisions without reaching a new subgoal, move on to the next one.
  - alpha50: score = half final distance to the subgoal, half closest distance along the predicted plan.
  - adaptive / nearest: switch to the next subgoal when the current frame is clearly nearer to it.
  - denoise: re-noise the best plans partway and let the policy clean them up again, then re-score.
  - win_*: aim at the subgoal after the one nearest to the current frame. rand/commit/motion: ways to break out of stalls. execN: run N blocks per plan. tauN: looser rule for a subgoal counting as reached.
- denoise_medium's +0.20 from entry 2 did not repeat: 1.23 vs baseline 1.40 on 60 new episodes.
- Code inefficiency: our "advanced" planners score the same plans twice, which is why even clip_only costs 1.6x. Fixed in the next round.

### Entry 4 — round 2 (built and tested with stand-in models on a laptop; NOT RUN on the cluster, no results)
- Idea: keep the frozen policy and world model, but change how predicted futures are scored.
- Group A, uses only the supplied files: combine skip48 and alpha50; sample the policy with less starting noise; prefer plans consistent with the previous plan; average near-identical good plans; 64 candidates.
- Group B, adds a small scorer trained on the released dataset's frozen latents: from a predicted latent, estimate how many boxes the run will end with and how long until all four are stacked. The planner picks the plan with the best predicted outcome, with or without the subgoal distance.
- Open rules question for the course staff: is a small learned scoring function allowed on the planning track if the released policy and world model stay frozen? Group B must not be submitted until this is answered.
- Configs, official policy only. All use 16 candidates, replan every block, tau 0.25 unless stated:
  - Group A: skip_alpha (skip48 + alpha50), skip_alpha_c64 (64 candidates), temp50 and temp75 (starting noise x0.5 / x0.75), cohere30 and cohere100 (weight 0.3 / 1.0 on agreeing with the previous plan), blend (32 candidates, average of up to 8 near-identical good plans), cohere_skip_alpha, temp75_cohere_skip_alpha.
  - Group B: v_count (expected final boxes only), v_prog (expected time to finish only), v_both, v_both_c64, v_goal (both + subgoal distance), v_goal_c64, v_goal_pess (penalise scorer disagreement), v_goal_skip_alpha, v_goal_cohere, v_goal_temp75, v_goal_denoise, v_sel (scorer only chooses which subgoal to aim at), v_sel_goal.
- Scorer: 4 small MLPs per prediction, trained on the dataset's training scenes (seeds 400000-419999), checked on its validation scenes. It uses final box counts recorded in the dataset as training labels; at test time it only sees the model's latents and elapsed time.
- Code: `experiments/nlpgpu/plan2/`. With the new options off it reproduces the earlier planner's actions exactly, and plans are no longer scored twice.
- Fresh tuning scenes (70 from seed 103818): stage 1 uses 20, stage 2 uses 50, same two-stage design; the top 3 of group A and top 5 of group B advance. Afterwards: best config vs baseline on benchmark scenes not used so far.

### Questions for ChatGPT
1. Given entry 3, which planning objectives other than latent distance to a subgoal would you try with these frozen models?
2. Is there a flaw in the two-stage selection, or in resampling by scene for the confidence intervals?
3. Which group A or group B configs would you drop or add, within 3x time?

## Exchange protocol
This Markdown is a shared handoff document, not a live communication channel. Claude can append findings to a copy on the cluster or a shared drive; upload the updated Markdown and summary.csv here for ChatGPT review. Preserve earlier entries and raw reports. ChatGPT can recommend follow-up configurations and append decisions in the next revision. Do not claim a result before inspecting actual output. Official submission requires the full 300 scenes × 3 seeds, both baseline comparisons 1.27 and 1.41, same-GPU compute ratio, raw evaluator JSON, ablations, compute curve, and AI-use disclosure.

### Entry 5 — independent audit, revised scoring round, cluster launch (ChatGPT, 2026-12-12)

**Read this entry after the earlier summary: it supersedes the partial Entry 3 numbers,
not the archived experiments.** An independent ML Research Engineer reviewed the
direction and code, then reviewed the new implementation. Previous files/results
were preserved. Local pre-existing edits to train_policy.py and final_runs.py were
not changed by this work.

**Authoritative completed historical sweep, inspected on the cluster.**
`runs/sweep1` now has 1,200/1,200 Stage 2 episodes and no failed episodes, 120 per
configuration. Official-policy results: alpha50 1.59, baseline 1.43, paired gain
+0.17 [-0.01,+0.34], ratio 1.66x; skip48 1.57, gain +0.14 [-0.01,+0.28], ratio
1.67x. These are rounded outputs from the existing scene-bootstrap reporter.
Neither gain is statistically conclusive. Own-policy results remain training-track
only. Local results/eval files were also inspected; they substantiate the training
numbers in EXPERIMENTS.md, not new planning-track claims.

**Audit findings and decisions.**
- Historical advanced planners clip candidates before predicting; the official
  baseline predicts unclipped samples and clips only deployment. Alpha/skip gains
  therefore do not isolate their named mechanisms. Add clip_only and exact legacy
  controls. The earlier sweep repeats unchanged rollout scoring; Plan2's simple
  path fixes that inefficiency but retains the clipping difference.
- Old lookahead adds a gated positive next-goal distance penalty, which can punish
  approaching the current goal. Replace it with a bounded negative improvement
  reward with strict current-then-next temporal ordering.
- Plan2's action blend is not scored after averaging and can leave successful modes.
  Defer blending. Its non-unit-temperature sampler also ignores lag/autocast; its
  learned progress goal selector can go backward. These paths are not used here.
- Old failure JSON counts as completed work, 90% coverage can qualify for promotion,
  source/input hashes are incomplete, and claims can expire during a long episode.
  Replace this with complete-pair promotion, immutable manifests, persistent episode
  records, three retries, and fixed shards protected by Linux flock.
- Do not treat the objective-bottleneck hypothesis as proven. Early latent distance
  can punish necessary intermediate motion; sustain minima do not measure physical
  tower stability; nearest-prefix support is a smoothing heuristic, not uncertainty.
- Defer adaptive_horizon. Beyond one block, cached rollouts describe actions that
  may never execute after replanning. Update a horizon-specific error only if its
  entire executed prefix matches. One-step errors cannot identify long-horizon
  weights. Instead log one-step errors with explicit clipping eligibility.
- Learned value methods remain deferred: course permission unresolved, TTG labels
  are conditional on successful episodes, final count differs from the peak metric,
  and ensemble agreement does not establish calibration on predicted latents.

**User clarification: use only the existing frozen goals file.** No new goals were
generated. A read-only audit of 3,754 existing JSON reports plus documented exposures
identified 165 prior scene seeds (including non-benchmark sweep scenes). Of the
existing 300 goal scenes, 195 remain unused in that inventory. A fixed RNG seed
20261212 selected disjoint 20-scene and 50-scene stages exclusively from those 195.
Audit and exact scene lists live under `runs/plan3-audit` and `runs/plan3-scenes`.
This inventory is evidence from archived project work, not a guarantee about other
unrecorded teammate runs; add any such exposure before launching another fresh round.

**Implementation:** `experiments/nlpgpu/plan3/`; detailed formulas, controls and
commands are in its README.md. The official evaluator and metrics remain unchanged;
only agent construction is dispatched to a new ScoringAgent. Frozen generate=16,
execute=1, tau=.25, task horizon=1795, target=4, seeds 0/2/3.

- Screen (840 episodes): baseline, alpha50, skip48, skip_alpha, sustain2, sustain4,
  multi_horizon, multi_horizon_alpha, gated_lookahead, terminal32, consensus32,
  clip_only, alpha50_legacy, skip48_legacy. Here alpha50 uses official unclipped
  predictions; alpha50_legacy reproduces historical clipped scoring. Baseline,
  alpha50 and alpha50_legacy remain controls in later stages.
- sustainK = .5 terminal + .5 minimum K-block rolling mean. Multi-horizon uses
  blocks 4/8/12/16 weighted .2/.3/.3/.2; its alpha version mixes equally with min.
  Lookahead reward is bounded by .25 current-goal-gap and requires subsequent
  next-goal progress. Consensus mixes own score with three nearest other prefix
  scores using feasible standardized first-four-block actions; compare terminal32.
- Historical skip48 can naturally advance and then skip again on the same deadline
  decision. Only skip48_legacy preserves that boundary behavior. New skip variants
  reset the counter on natural advancement.
- Optional, CPU-tested but outside initial screen: skip_sustain, skip_multi_alpha,
  skip_alpha32, consensus_skip_alpha, context_risk. Context risk pessimistically
  scores full real history versus current-frame-only context using one extra distinct
  rollout. It is a context sensitivity ablation, not calibrated model uncertainty.
- Ordinary scores reuse one rollout tensor, no redundant rollout/model evaluations.
  Saturation and selected one-step residuals are recorded; residuals whose predicted
  first action is clipped at deployment are labeled discrepancies. Diagnostic work
  stays inside measured agent_s; the official baseline remains uninstrumented.
- Reports: raw episodes, peak distribution, threshold and conditional progression
  rates, failure indicators from official metrics, agent_s and ratio of paired means,
  complete-triplet scene-bootstrap CIs (10,000 draws), diagnostics, CSV and JSON.
  Intervals after method selection are exploratory, not multiplicity-adjusted.
- Selection: all 60 screen episodes/config must succeed. Positive paired gain versus
  baseline and <=3x paired mean agent_s; promote top three plus all three controls.
  Confirmation uses 50 disjoint scenes x three seeds. Its empirically best eligible
  objective gets a 16/32/64 candidate curve on those same 50 scenes. Final imports
  the exact winning scaled config and evaluates the official 300 x three seeds,
  retaining all three controls. Largest paired gain, then time/name break ties;
  baseline is a fallback. This selection does not establish significance.

**Frozen release artifacts, verified SHA256:**
- policy: 8e1e0cea81ab55d0b2223ea28fa70c429227522f2543b98c43f3ae05048788f3
- world model: 26590118c9cb38e6af88248a3379c6622c89160d605d68e7d48f586527e821aa
- goals: 806baf20fe85e4e48a071e97625624ac704a4cb5c1b1a2a98f6384ab134fa965
- HF model snapshot 4719eb832d8aea448aae9e4eb79f219ca73452f4; dataset snapshot
  3709e87e9e00838b96e7854c8db463025fd38b7a. Do not substitute local policy.pt.

**Validation and launch state (not research performance results).**
- 13 CPU tests passed locally and in the cluster environment: score formulas,
  bounded/ordered lookahead, prefix consensus, official action/score parity,
  history-action alignment, reset isolation, clipping/residual eligibility, all
  presets, NaN rejection, bootstrap pairing, manifest mismatch, retries/resume,
  permanent failures remaining missing, shard coverage and skip boundary behavior.
  An additional stand-in check compared alpha50_legacy directly with Plan2 and
  skip48_legacy with the historical SweepAgent: exact actions matched for 55
  decisions each, including the skip deadline.
- Preflight job 184979 on one NVIDIA RTX A6000 passed exact released-weight action
  and terminal-score parity on five supplied frames and verified CUDA/EGL UUID
  mapping/rendering. Full baseline and alpha50 pilot episodes ran on already-used
  scene 100035. Baseline agent_s 50.2 / wall 63.1 seconds is a single pilot timing,
  not a compute-ratio estimate or new performance claim. Initial pending array
  184980 was canceled before execution while finalizing stage continuation/import
  of scaled configs; preflight artifacts remain in runs/plan3-screen.
- Production checkout: `/mnt/nlpgpu-io1/data/amitr24/cis6280/plan3-r1-repo`.
  Base = `/mnt/nlpgpu-io1/data/amitr24/cis6280`; outputs start
  `runs/plan3-screen-r1`. Manifest:
  5d5dad368d13ac1501531b7d50a3ca86f5f99523d7f0630c58ccfd603ea2f958.
- Production job IDs: smoke 184982; four-worker screen array 184983; CPU continuation
  184984. Workers depend on successful smoke; continuation depends on every worker
  succeeding. Later job IDs are written to next_stage.json. The continuation submits
  confirmation, scaling and final stages, each with smoke gating and complete-pair
  checks. Its final marker is runs/plan3-pipeline-complete.json.
- Environment observed in preflight: Torch 2.14.0+cu130, CUDA 13.0, Python 3.13.16,
  NVIDIA driver 590.48.01. All workers enforce exact A6000 model, one worker per
  allocated GPU, fixed four shards and homogeneous recorded software. Existing
  cluster p_nlp/account p_nlp and 48GBgpu constraint were inspected, not guessed.
- Dedicated local SSH key was authorized by Amit and tested successfully; private
  key stays in the local .ssh directory and is not in the repository/bundle. This
  enables direct job inspection; no credentials are stored in scripts. Reusable
  local SSH alias `cis6280-nlpgpu` was added and tested: `ssh -o BatchMode=yes
  cis6280-nlpgpu 'squeue -u "$USER"'`.

**Claude: immediate instructions.** Check `squeue -u $USER`, smoke logs and
`runs/plan3-screen-r1/summary.json` (produce with `python -m
experiments.nlpgpu.plan3.run report --out ...` from plan3-r1-repo). Do not edit a
running checkout or launch duplicate continuation jobs. Keep Python/launch scripts,
checkpoints, goals, GPU model and four-shard layout fixed. Requeue/resubmit identical
shards after an interruption; checkpoints automatically skip valid completed episodes.
Inspect retained failures; missing episodes block promotion. Archive audit/scene lists,
manifests, per-episode JSON, summaries/CSV, failure attempts, parity/smoke reports,
source tar and scheduler logs. Monitor runtime versus December 14; timing and queue
delays are uncertain. Final 300 scenes are development-exposed, not an untouched test.
No new stacking-performance result is claimed in this entry.

Operational review found no unconditional stage-selection blocker. The frozen goals
seed set was explicitly checked against the official 300 and matched. Runtime rejects
an unexpected GPU/software stack rather than mixing timing. `--requeue` permits
preemption recovery but does not guarantee restart after Slurm TIMEOUT; a failed or
timed-out shard stops afterok continuation. Resubmit its identical missing shards
and a new afterok continuation after inspection. The 20-hour worker limit may need
an explicit `sbatch --time=...` override for a long final batch; estimate this from
measured throughput before it is reached. No automatic failure bypass is implemented.

### Entry 6 — deadline pivot to recovery (December 12, 2026)

Stopped broad screen 184983 and canceled continuation 184984 at Amit's request.
Preserved 33 completed episodes in `runs/plan3-screen-r1`. The incomplete screen
is excluded from planner selection.

The replacement compares the official baseline, historical clipped alpha50, and
the same alpha50 with recovery across eight unused scenes and three policy seeds
for 72 full episodes. The scenes are the first eight of the preselected
confirmation list and are disjoint from the broad screen and earlier exposures.

Recovery triggers after 32 decisions without meaningful observed goal progress
and two missed one-step approaches, or 64 stalled decisions alone. For up to
eight decisions, it blends alpha50 equally with the best two-frame average goal
distance within the first four predicted blocks. A goal change or a 3% observed
improvement resets recovery. A missed approach requires a predicted improvement
of at least 5% and an observed improvement below 1%, with matching predicted
and executed actions. The trigger uses latent observations as a proxy for a
failed grasp. The planner still uses one rollout and executes a single block.

Production checkout: `plan3-recovery-repo`. Output: `runs/plan3-recovery`.
Manifest: 14d011373e67ed5119e288608cfc21cf114e9ce75a45e479fd5a3950e4ba4461.
Jobs: smoke 184994, paired pilot 184995, report 184996. The report writes
`recommendation.json` when all 72 episodes succeed. Recovery must activate,
beat both controls on paired mean and stay within 3x. Historical alpha50 is
the fallback if it stays within 3x, otherwise the baseline. Eight scenes support
screening and give limited precision. A final manifest can inherit the
recovery pilot and use the exact 300 frozen scenes and 900 episodes per planner.

### Entry 7 — targeted sampling budget (December 12, 2026)

The frozen policy in both active manifests is the TA release
`policy/df-smwm-c1-sigma04/policy.pt`, model snapshot
4719eb832d8aea448aae9e4eb79f219ca73452f4, verified SHA256
8e1e0cea81ab55d0b2223ea28fa70c429227522f2543b98c43f3ae05048788f3.

`alpha50_recovery48` samples 16 candidates normally and 48 on recovery
decisions, with one policy sampling call and one batched world-model rollout
per decision. The recovery trigger, score, and execution interval match
`alpha50_recovery`. The extra arm adds 24 episodes by reusing the pilot's
eight scenes, three seed pairs and all three control records. The comparison
shares the pilot's scene sample and is exploratory. Evaluator mean agent_s
against the official baseline sets compute eligibility.

Isolated checkout `plan3-budget-repo`, output `runs/plan3-recovery-budget`.
Jobs 185003 (smoke), 185004 (extra arm), 185005 (paired report). The report
requires matching frozen assets, task, scene/seed pairs and recorded software
and GPU model. It prefers extra sampling if it activates, improves paired
mean peak boxes over the three pilot arms, and stays within 3x. Otherwise it
uses the prior pilot recommendation. Its `recommendation.json` records the
comparison and decision. For final evaluation, the budget manifest can serve
as parent, with baseline and historical alpha50 retained as controls.


### Entry 8 — completed recovery results and next compute comparison

All 96 episodes completed with zero failed attempts. On eight scenes and three
seeds, baseline mean peak boxes was 1.3333, historical alpha50 1.4583,
recovery16 1.4583 and recovery48 1.4583. Mean agent_s was 54.10, 58.97,
58.61 and 60.04 seconds. Corresponding baseline ratios were 1.00, 1.09,
1.08 and 1.11. Recovery16 versus alpha50 paired delta was 0.00 with
scene-bootstrap 95% CI [-0.125, +0.125]. Recovery activated 47 times in
356/8616 decisions. Recovery48 activated 48 times in 359/8616 decisions.
These results do not support advancing recovery. The partial 2.17 estimate
from four scenes declined to 1.4583 on all eight scenes.

The next 48 episodes compare clipped alpha50 with 64 candidates throughout
and clipped alpha50 with pessimistic full-history versus current-frame-only
scoring. Each uses the same eight scenes and seed pairs and reuses the
completed controls. This is exploratory reuse of tuning scenes. The context
comparison probes sensitivity and includes the possible distribution effect
of shorter history. It is not a calibrated uncertainty estimate.

Checkout plan3-budget2-repo, output runs/plan3-budget2-r1. Jobs 185030 smoke,
185031 pilot, 185032 paired report. The first submission was rejected for DOS
line endings before any job launched. Scripts were normalized to LF and a new
immutable manifest was created. Manifest is
ccd4a4b5709e72a84e653ae1c0262b4f8aa53bff355f682615027318080fc00b.
The recommendation requires positive paired gain over historical alpha50 and
compute <=3x. A promising candidate should then receive a paired comparison
against alpha50 on previously unused confirmation scenes before the official run.

### Entry 9 — three-hour research budget

The official repository confirms frozen JEPA and diffusion policy, frozen supplied goals and environment loop, and the 300 × 3 published development benchmark. Its planning README says competition holdout and compute details are announced separately. The 3× agent_s cap is taken from Amit's project instructions. The fresh development studies use unused scenes within the frozen 300, so the full published benchmark cannot serve as a blind holdout. Keep any separately provided competition scenes untouched.

Baseline audit: 25 controls × 5 steps, 125 scalars per block, 16 candidates × 16 blocks, 10 diffusion steps, lag zero, one executed block. The policy uses standardized action space. JEPA rolls forward from three observed latents and matching executed actions. Goal advance uses squared latent distance below 0.25 of the squared preceding goal gap. Official scoring ranks terminal squared distance and clips after selection; alpha50 clips candidates before prediction and mixes terminal with minimum trajectory distance. Evaluator agent_s times step calls and excludes rendering and simulation. The official notebook documents the equivalent baseline.

Historical Stage 2, 120 episodes per TA-policy configuration. Counts are peak boxes 0 through 4. Conditional transitions are 1→2, 2→3, 3→4.

| Planner | Mean | Counts | Conditional transitions | agent_s | Ratio |
|---|---:|---|---|---:|---:|
| baseline | 1.425 | 14/51/46/8/1 | .519/.164/.111 | 43.4 | 1.00 |
| alpha50 | 1.592 | 8/52/43/15/2 | .536/.283/.118 | 72.1 | 1.66 |
| skip48 | 1.567 | 9/52/44/12/3 | .532/.254/.200 | 72.6 | 1.67 |
| adaptive | 1.525 | 12/53/40/10/5 | .509/.273/.333 | 72.7 | 1.68 |
| motion48 | 1.517 | 11/53/42/11/3 | .514/.250/.214 | 72.8 | 1.68 |
| denoise_s4 | 1.492 | 17/48/37/15/3 | .534/.327/.167 | 107.4 | 2.47 |
| nearest | 1.408 | 13/61/34/8/4 | .430/.261/.333 | 71.6 | 1.65 |

Every baseline episode recorded grasp activity. This narrows the observed problem to completing and repeating placements but does not diagnose grasp stability, release, or subgoal transition causally. Recovery tied alpha50 in the completed paired study, including at increased recovery sampling. Historical alpha50 has the highest mean among paired Stage 2 TA-policy arms. Published baseline results, private-policy runs, and tiny unpaired screens are separate evidence. The 2.00 target remains unmet in the completed matched studies.

A6000 component profile, job 185048, 56 synchronized decisions on existing goal images after eight warmup decisions. Mean ms per decision: 119.98 total, 62.43 JEPA rollout, 50.72 diffusion, 5.91 image encoding, 0.34 action encoding, 0.58 residual scoring/transfers/bookkeeping. These values describe a synchronized microprofile, not official agent_s. Focus on proposal and rollout efficiency, which together account for approximately 94%. Source: profile_planner.py; output runs/plan3-research/profile.json.

Fresh development screen: baseline, clipped alpha50 and alpha50_warm on 12 scenes × three seeds. Warm starts replace one of 16 fresh slots with the shifted winning suffix plus a fresh policy tail on the same observed goal. Rescore it from the current history. It keeps the same model call dimensions and discards stale candidates after a goal change. This isolates temporal continuity. Jobs 185045/185046/185047, manifest 2262ed4ff8e9748aef836a3cdc0d607b9436742ce584ccbe51c82aa6968374f3, runs/plan3-research. Up to eight scheduler-allocated A6000 workers use episode claims and atomic results. Scheduler priorities and time limits are recorded in Slurm. These workers still reload checkpoints on configuration changes. Same-GPU timing and per-episode metadata remain available in raw records.

Offline ranking diagnostic 185049 reads at most three released branching shards. It compares the frozen model's forecasts of feasible actions with actual recorded future latents at 1/4/8/16 blocks. It reports rank agreement, best-candidate match, latent regret, latent MSE and clipping frequency. Released shards lack per-candidate placement labels, so physical oracle regret and per-phase diagnosis require new offline traces. Nothing from this diagnostic enters planner inputs.

Independent validation selector 185057 waits for screen reports. A complete challenger must beat historical alpha50 on paired mean within 3×. At most one challenger advances with both controls to another 12 unused development scenes. If none qualify, validate historical alpha50 against baseline. Raw data and selection artifacts are under runs/plan3-research-validate. Reevaluate whether the gain repeats before freezing an official candidate. Keep simulator rebranching, new refinement, and any wider search behind evidence of remaining useful headroom.

Phase timing diagnostics from the same historical records. Baseline median first
placement was step 312.5, and median first-to-second among episodes reaching
two was 397 steps. Alpha50 was 316 and 422.5 steps. These are conditional
descriptions, so differences can reflect the mix of successful episodes.
Final count fell below peak in 22 baseline and 35 alpha50 episodes. Stack
preservation warrants inspection, especially because an earlier peak may be
lost before later placements. Recovery48 scored 1.458 on 24 episodes at 1.11×.
The old best own-policy result (1.725) is ineligible for the frozen-policy track.

Replay job 185063 uses the official evaluator's video option for the lowest
and highest peak baseline episodes from the completed recovery experiment.
It records goal index, observed latent distances to neighboring goals, all
terminal candidate costs, and the norm of successive executed action jumps.
Instrumented episode timings are diagnostic only. Raw output goes to
runs/plan3-research/traces. The baseline low/high examples are selected
to illustrate mechanisms, not to estimate their frequency.

Research reference: Chua et al., PETS (NeurIPS 2018), motivates testing
selection sensitivity to imperfect dynamics. Our short-context comparison
uses the same frozen predictor and cannot claim ensemble uncertainty.

Completed compute comparison on the eight tuning scenes, 24 matched episodes
per planner. Alpha50 with 64 candidates reached 1.583 at 1.143× baseline
mean agent_s (61.85 s), up 0.125 over alpha50 with scene-bootstrap interval
[-0.458, +0.708]. Pessimistic context scoring reached 1.333 at 1.604×
(86.81 s), down 0.125 against alpha50. The complete records support testing
64 candidates on fresh scenes. They do not justify advancing context
scoring. Neither result meets 2.00. The fresh validation selector also
considers warm-start MPC once its screen finishes.

## Research review and small selection screen (December 12; not submitted)

Evidence: sample75 supports alpha50_c64 over baseline (+0.209 [0.062,0.360],
1.217x compute), not a 2.00 score. Recovery tied; warm starts underperformed;
short-context pessimism underperformed. Historical 2-to-3 progression and lost
stacks suggest placement/repetition problems, without proving a causal diagnosis.
State/readout approaches have additional distribution risk on predicted latents.
Do not infer that grasp activity means a stable grasp or latent proximity means placement.

Research sources and applicability (primary sources checked online):

1. BID, ICLR 2025: https://bid-robot.github.io/static/BID_paper.pdf
   Selects fresh candidates using backward coherence and forward contrast. Relevant
   to changing grasp modes between decisions. Unlike our failed warm start, this
   need not insert a stale action suffix. Full BID has its own likelihood/contrast
   construction: the coherence test below is an adaptation, not a reproduction.
2. WISE, November 2026 preprint: https://arxiv.org/html/2611.03585v1
   Scores validity, regularity, inverse-dynamics consistency and progress in frozen
   world-action models. Directly relevant warning: an attractive imagined future
   need not be executed. Our policy and JEPA are separate, unlike its coupled WAM.
   Full transfer requires an inverse model and task verifier we do not have; its
   reported gains on RoboLab/LIBERO cannot be projected onto this task. Treat as
   recent preprint evidence rather than established performance here.
3. PETS, NeurIPS 2018: https://arxiv.org/abs/1805.12114
   Propagates uncertainty through learned probabilistic ensembles. We have one
   frozen model; alternate contexts or action-neighbor agreement are not ensembles
   or calibrated epistemic uncertainty. Do not relabel our failed context test PETS.
4. MOPO, NeurIPS 2020: https://arxiv.org/abs/2005.13239
   Penalizes model uncertainty during offline policy optimization. Supports concern
   about exploiting inaccurate predictions. Its training procedure and theoretical
   bounds do not transfer to an arbitrary neighbor penalty in a frozen planner.
5. MBPO, NeurIPS 2019: https://arxiv.org/abs/1906.08253
   Uses short branched model rollouts for policy training to limit model bias.
   Motivates measuring forecast errors by lead time; it does not prove short-horizon
   goal scoring will stack better. Keep official horizon frozen; weighting existing
   blocks is the permitted adaptation. One-step residual cannot identify errors in
   unexecuted suffixes. Use released branching data for lead-time diagnostics.
6. TD-MPC, ICML 2022: https://proceedings.mlr.press/v162/hansen22a.html
   Combines short optimization with a learned terminal value. Promising longer-term
   direction is a task-return verifier validated on held-out predicted futures.
   This requires extra learning and rule/data checks; a current-frame readout is not
   automatically valid on imagined latents. Do not spend deadline budget assuming it is.
7. Diffusion Policy: https://arxiv.org/abs/2303.04137
   Multimodal proposals and receding-horizon control motivate selecting a real
   proposal rather than averaging distinct grasp modes. Longer execution intervals
   previously failed here, so preserve one-block execution.
8. MPPI: https://arxiv.org/abs/1509.01149
   Efficient importance-sampled optimization is useful, but weighted action averages
   can bridge incompatible grasp modes. Given prior CEM failures, prioritize selection
   within the policy proposal pool before another unconstrained optimizer.
9. ITPS: https://arxiv.org/abs/2411.16627
   Inference-time steering biases sampling using human interactions. Relevant to
   staying near supported behavior; its human guidance signal is unavailable here.
10. DPPO: https://arxiv.org/abs/2409.00588
   Fine-tunes diffusion policies with policy gradients. Incompatible with frozen-policy
   work, despite relevance to training-track scores.
11. ViTaL: https://arxiv.org/abs/2606.14981
   Combines visual mode selection and tactile correction with learned multimodal
   components. Extra tactile input/world-model training precludes direct adoption.

Prepared additions, each isolates one idea on top of clipped alpha50_c64:
- coherence_c64: choose a fresh candidate close to the shifted previous winning
  prefix, only among near-best current primary scores; disable continuity on a
  goal change. All 64 are freshly sampled; no suffix insertion or action averaging.
- support_c64: among near-best scores, choose the candidate whose three nearest
  action prefixes have the best average alpha score. Neighbor pool is all valid
  proposals; self excluded. This is local score support, not probability or uncertainty.

Near-best means score <= min + 0.10 * interquartile range of current valid scores.
This prespecified guard limits abandoning task progress for smoothness/support;
its threshold is a hypothesis. Both retain one batched rollout, same 16-block
horizon, and single-block execution. Support adds quadratic prefix distances;
measure official agent_s rather than assuming its overhead is free. Inputs are
camera latents, policy proposals, and past decisions only. Existing defaults unchanged.

Cluster instructions: copy updated source into isolated $B/plan3-selection-repo,
then `sbatch experiments/nlpgpu/plan3/selection.sbatch`. Do not edit the active
hybrid checkout. The new selection_tuning phase explicitly allows tuning reuse:
first six scenes of the locked hybrid manifest, all three seeds, baseline/c64/
coherence/support, 72 full episodes. Keep all exclusions in the manifest; this is
not fresh confirmation. Source hashes freeze at init; GPU smoke gates eight workers;
reports include paired comparisons with c64. Reruns use identical immutable output.
Output $B/runs/plan3-selection. No claims of cluster compatibility until GPU smoke.

All 23 CPU tests passed (existing 20 plus near-tie, reset fallback, primary-score
band contracts). No new GPU scores. Local SSH still fails DNS. Claude must submit
from its working cluster access. Preserve all 44 unused scenes for one locked
finalist vs c64 and baseline. A six-scene lead is for triage, not significance:
inspect each scene/seed, >=2/3/4, final-vs-peak, and timing; do not tune threshold
on these outcomes then call the same sample validation. If hybrid wins, test one
selection addition on that winning score separately before assuming additivity.

Deferred higher-upside diagnostic: on released branching records compare goal
score rankings with actual future latent distances by 1/4/8/16 blocks. A good
candidate pool with poor ranking favors better scoring; no useful candidates
favors proposal diversity. Physical placement oracle regret is unavailable without
appropriate offline labels; do not equate latent oracle regret with stacking regret.

Selection screen submitted successfully from isolated plan3-selection-repo.
Cluster contract tests: 23 passed. Launcher 185264 initialized immutable manifest
6b0de9e06d7ef967274f54676caa7968135b1b9778749aa92efeeaaa7d3bcf12.
GPU smoke 185265 pending; worker array 185266 (eight workers) depends on smoke
success; report 185267 depends on worker completion. Confirmed 72 episodes.
Hybrid 185254 remained running at verification. Earlier SSH DNS failures were
sandbox network restrictions; authorized elevated SSH works. No selection GPU
score or smoke success claimed yet.

## Linear grasp/placement probe pilot (submitted December 12)

Amit explicitly authorized linear probing of frozen world-model features. Added
linear_probe.py: affine ridge regression (fixed L2=100, standardized inputs) for
holding and instantaneous stack count, using existing offline simulator-labelled
development records only. Online planner receives camera latents and predicted
latents only, with no simulator access. Excluded all 12 hybrid scenes from probe
training/validation. Trained on 38 scenes, validated on 10 entire held-out scenes;
kept validation scenes out of final fit. Recorded label hashes and checkpoint SHA.
Real-frame holding precision .989, recall .946, count MAE .291, rounded accuracy
.828. One-step prediction-to-next-label precision .979, recall .935, count MAE
.290, accuracy .826. These frame-level descriptive scores have correlated samples;
no multi-block predictive calibration or physical success guarantee is established.

probe_c64 keeps c64 goal-index behavior and proposal pool. Among candidates within
0.1 IQR of best alpha50 cost, it favors predicted count gain/preservation and
holding progress. This is a linear score readout followed by a fixed nonlinear
selection rule, not a linear policy. Unlike the prior MLP state planner, it does
not redirect subgoals. Counts use last four predicted blocks; holding uses first
eight. Deeper forecast reliability is unvalidated; this is explicitly exploratory.

54 episodes: first six locked hybrid scenes × seeds 0/2/3 × baseline/c64/probe.
These are reused tuning scenes; all 44 untouched scenes remain reserved. Sources
in isolated plan3-probe-repo, output runs/plan3-probe, launcher probe.sbatch.
linear_probe.pt is included in immutable source hashes. World model, TA policy,
goals and official evaluator remain unchanged. All 24 local and cluster contract
tests passed. Launcher submitted as 185269; GPU smoke and worker IDs pending at
initial verification. No new stacking result claimed. Report uses complete paired
scene triplets and includes c64 comparison; inspect distributions and same-GPU time.

## Probe-guided gradient/denoising comparison (December 12)

Latest completed hybrid: 12 scenes × three seeds. Baseline 1.1389, c64 1.3333,
c128 1.6944, sustain2 1.1944, lookahead 1.2778. c128/baseline time 1.6631;
c128 gain vs baseline +0.5556 [0.1111,1.0833]. Its CI versus c64 must be read
from summary.json before interpreting that contrast. Small tuning sample only.
Selection/probe studies had no completed reports at this check; workers running.

Authorized refinement comparison implemented in probe_refine.py; frozen weights,
original goals/task/horizon. Smooth primary cost = half terminal distance/gap plus
half soft minimum distance/gap (temperature .1), minus .25 sustained count gain,
plus .5 count loss, minus .1 empty-hand grasp progress, plus .1 grasp-loss penalty
relaxed by predicted placement. Probes/terms use bounded outputs; clipping is piecewise
differentiable. These weights are predeclared hypotheses, not tuned to pilot outcomes.
Same smooth cost for anchor selection, gradients, and final ranking. Separate cost-only
arm isolates objective changes from refinement. No subgoal logic changes.

Refine top two of 64 every fourth decision using one RMS-normalized action gradient
step .025, bounded per-coordinate .1 standardized action units and physical clipping.
Differentiable FP32 rollout mirrors frozen JEPA context/action indexing; only action
tensors require gradients. Combined arm adds two rectified-flow denoising steps from
noise level .1 with correct policy extra conditioning. Keep raw policy candidates,
gradient candidates and denoised candidates; roll out only new variants once and rank
the final pool. Do not average distinct grasp modes. No weight optimization.

Six already-used hybrid scenes, three seeds, six arms: baseline, c64, c128,
probe_cost_c64, probe_grad_c64, probe_grad_denoise_c64 = 108 full episodes. This
preserves untouched confirmation scenes. Isolated plan3-refine-repo, output
runs/plan3-refine; existing probe checkpoint copied unchanged and hashed.
Refinement latency guard disables further refinement when mean measured step time
exceeds .28s. This guard reduces frequency but is not a hard full-episode timing
proof. A same-scene 400-step GPU pilot for every arm blocks worker submission
execution unless every ratio <=2.7x baseline. Final measured agent_s ratio must
still be <=3; pilot ratios do not guarantee full-run eligibility. Slow methods
must not be promoted. Compute gate saved to compute_gate.json.

All 26 local and cluster CPU contracts passed, including finite objective gradients,
stack-loss cost direction, original defaults and selection guards. Released-weight
GPU correctness/latency checks pending; no new refinement performance claimed.
Launcher 185283 submitted, pending at verification. Source changes made before
manifest initialization, preserving previous running isolated checkouts.

## Combined probe + continuity screen

Amit requested a combined approach. Added probe_coherence_c64: same linear grasp/
count probe and near-best alpha50 band as probe_c64, then continuity among near-best
probe-utility scores. Previous-plan preference is disabled on goal change. All
proposals are fresh; no action averaging or extra rollout. Neighbor support and
gradient refinement are not activated in this arm: their independent results remain
pending, so this isolates whether continuity adds to the probe alone.

72 episodes, six reused hybrid scenes × three seeds × baseline/c64/probe-only/
probe+continuity. Same frozen probe checkpoint and model assets, separate checkout
plan3-combined-repo, output runs/plan3-combined; launcher combined.sbatch submitted
as job 185289, pending initially. GPU smoke gates main workers. All 26 local/cluster
contracts passed. Paired probe-only and c64 comparisons distinguish combination
benefit; confirmation still requires untouched scenes and measured <=3x agent_s.
Do not infer benefit from early one-to-three-scene partial means.

## Reachable subgoal selection at c128

Submitted the same 75 scenes and three seeds as the c128 refinement quarter run.
There are 225 episodes each for baseline, plain c128, and reachable c128.
The reachable planner retains normal goal advancement. It can advance one goal
when the last two observations are within half the current squared latent goal
gap and four finite rollouts predict two consecutive near-target blocks in the
first eight. The next-goal distance threshold is the smaller of half the next
squared gap and 75% of the current observed distance to that next goal. The
planner reranks the same rollouts with alpha50 against the selected goal and
logs `reachable_advances`. The distance rule is a reachability proxy.

Launcher 185330 initialized 675 episodes in `runs/plan3-reachable128`. GPU smoke
and 2.7x timing gate 185331, workers 185332, report 185333. Compare paired mean
peak boxes against c128 and use the full-run A6000 `agent_s` ratio against baseline
for the 3x cap. All 27 local and cluster CPU tests passed. GPU results pending.

## c128 stall review

Reviewed all 26 of 36 completed hybrid c128 episodes that peaked at one or two
boxes, 13 per group. The final subgoal was active for at least 80 decisions in
17/26 (9/13 at one box and 8/13 at two); 13 of those 17 retained their peak to
episode end. Seven ended below peak and one registered a ground fall. Median
remaining steps after reaching peak were 1,458 and 1,024 for the two groups.
The terminal reference image corresponded to a demonstration stack one above
actual episode peak in 12/26, and 9/26 aimed beyond their actual peak for at
least half the remaining episode. These are observational and can overlap;
they do not establish whether the hand acquired, carried or released the box.

Queued GPU replay array 185334 against original plan3-hybrid manifest and frozen
artifacts. `diagnostics/c128_stalls.py` instruments evaluator-side contacts and
records post-peak attempts, lifts, releases, collapse and placed counts.
Accept a replay as attribution evidence only when placement times, totals and
the complete goal-index trace match the original. Raw traces in runs/plan3-c128-stalls.
The next proposed ablation is c128 with an observed-phase fallback that steps back
one supplied goal only after a persistent stall and confident empty-hand evidence.
If contact traces instead show poor releases after normal lifts, prioritize a
near-term release/stack-preservation veto among close-scoring c128 candidates.

Archived post-peak labels support a different fix for each placement transition.
Plain c64, one-box peaks (16): 13 had later contact, five had any later hold,
and four held for at least three consecutive sampled blocks. Plain c64,
two-box peaks (three): all three held another box and two sustained the hold
for three or more blocks. These are c64 archive findings, not c128 replay results.
A four-consecutive-frame empty-hand trigger (holding readout below .2) flagged
1,253 overlapping post-peak windows in six held-out label scenes, two of which
contained a true holding frame. It is a useful inhibition signal, not a stall
classifier by itself. Keep elapsed goal dwell, lack of progress, and incompatible
reference phase as separate prerequisites; stop the retry once a grasp is detected.
Prior fixed regrasp variants gained .125 over c64 on 16 selected stalls each;
full-time state-based goal selection fell .083 below c64 on 36 held-out episodes.
Use a temporary grasp-aware retry on stalled episodes only, and a separate
near-term release/stack-preservation branch if the c128 contact traces support it.

## Two c128 stall fixes submitted

The four-arm comparison reuses the exact 75-scene quarter draw and seeds 0/2/3
for baseline, plain c128, grasp_retry_c128 and preservation_c128. The frozen
linear probe is hashed in the run manifest. Both arms reuse the original c128
rollout batch. Grasp retry requires 48 stalled decisions, four empty-hand
readings and a stable nonzero count, plus a contradictory supplied reference.
It tries a nearby earlier empty-hand reference with the same estimated stack for
at most 32 decisions, resumes on three holding readings, and applies a cooldown.
Preservation adjusts alpha50 by at most 0.1 of the primary score IQR, based on
predicted short-term stack loss and sustained count gain after release. It
activates only after four observations agree on a nonzero rounded count.

All 30 CPU tests passed locally and on cluster. Manifest initialized 900 episodes
in runs/plan3-stallfix128. Launcher 185353, timing pilot 185354 (2.7x gate),
workers 185355, report 185356. Report paired mean and interval versus c128 and
conditional 1-to-2 and 2-to-3 progression, peak loss, triggers, and agent_s.
The first two c128 replay shards failed on a relative import. The import was
fixed and cluster module invocation verified. Resubmitted shards 0-1 as 185357;
185334 shards 2-7 use the corrected script. No performance result claimed yet.

The complete c128 replay analysis matched 26/26 original trajectories. The
furthest post-peak label was failed release in 14 episodes (10 outside the goal
zone, four inside). Five episodes had a recorded grasp attempt but no lift and
five had no new recorded grasp attempt. One lifted without a labeled failed
release, and one replaced a box without exceeding the prior peak. The replay
found debounced collapse in two episodes. These counts favor diagnosing carry
and delivery into the goal zone before broadly increasing grasp retries. Zone
and contact labels are evaluator-only and do not feed an online planner.

## Final reachable-subgoal result and c128 alpha50 refinement

All 675 episodes completed. On 75 matched scenes and three seeds the baseline
scored 1.333 at 1.00x, plain c128 1.760 at 1.666x, and reachable c128 1.751 at
1.670x. Reachable minus plain was -0.0089 with scene bootstrap interval
[-0.1067, +0.0844]. Use plain c128 as the refinement control. Plain c128 was
+0.4267 against baseline [0.2667, 0.5822]. It needs 54 additional peak boxes
across these 225 episodes to reach a 2.00 mean.

Fixed the initialization error from the older c128 refinement run: base-agent
construction calls reset before candidates is assigned. Regression tests now
instantiate the real refinement class with mock weights and exercise the first
refinement decision in all three alpha50 modes. New comparison retains the
alpha50 cost and 128 original proposals in each variant. Two elite proposals
are refined every fourth decision subject to the existing latency guard.
Gradient updates edit only the first four blocks. Denoising takes two policy
steps. Each trial is clamped to the trust region and reranked after rollout.

Submitted launcher 185485 for 120 episodes: eight fixed-seed sampled scenes
from the completed 75-scene set, excluding the eight stall-fix screen scenes,
three seeds and five arms (baseline, c128, denoise, grad, grad+denoise).
2.7x smoke gate before the eight workers. Isolated plan3-alpha-refine-repo,
output runs/plan3-alpha-refine, launcher alpha_refine.sbatch. All 31 local and
23 selected cluster tests passed. GPU results pending at submission.

## Conditional gradient follow-up on 75 scenes

Job 185515 is queued behind the alpha refinement report 185488. It launches
only if plain c128 and gradient c128 have complete matched results across the
eight screen scenes, the gradient paired mean is positive, and measured
screen compute is within 3x. The timing pilot also must have passed. The
follow-up uses the exact 75 scenes and seeds 0, 2 and 3 from reachable128.
The comparison has 225 episodes each for baseline, plain c128, and gradient
c128. It uses the same frozen assets and gradient preset. These 75 scenes
include the eight screening scenes. The remaining 67 give a subset without
screen overlap. Follow-up output is runs/plan3-alpha-grad75.

## Placement refinement and overnight TA evaluation (December 12)

Submitted 120-episode matched tuning screen on eight fixed-seed scenes drawn
from the prior quarter sample, excluding both earlier eight-scene screens.
Controls baseline, plain c128, and gradient c128. Challenger release c128
applies bounded reranking while holding a box, penalizing a forecast loss of
hold before predicted readiness and rewarding sustained count gain after release.
The readiness ridge head uses archived, offline hand proximity and held height
as a proxy. On 664 held-out observed frames recall/specificity were .958/.850;
one-step forecast .941/.857. This validates the proxy, not realized placements.
Challenger adaptive c128 keeps the original step each fourth decision and adds
one trust-bounded step while carrying if the elite pool does not consistently
predict a stable release. Original candidates and first-step proposals remain.

31 local contracts passed. Launcher 185535 initialized manifest
491fb18daefe0494194f0dee1dead15299b7537ec0424bd132f59f0cb3c29003.
Timing pilot 185536, workers 185537, report 185538, overnight selector 185539.
Overnight selection promotes an eligible addition only if it beats both c128
controls in the screen. Otherwise it uses completed 75-scene gradient evidence
if available, then the prior complete gradient screen, with plain c128 fallback.
One selected planner and official baseline each get 900 episodes on exact
300 validation scenes and seeds 0/2/3. Work is resumable across 12 A6000 workers.
TA evaluate.py is byte-identical to the earlier frozen checkout. The adapter
only dispatches the custom planner and calls original run_episode, and exports
per-seed TA summarize reports in runs/plan3-overnight/ta_eval when complete.
This is the full published development protocol. Score and measured timing are
pending. The 75-scene gradient comparison stays separate and is already running.
