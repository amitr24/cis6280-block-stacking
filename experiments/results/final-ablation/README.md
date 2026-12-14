# Experiment A · Planner ablations

All nine arms share 100 validation scenes × seeds 0, 2, 3. Each mean uses 300 episodes. The time ratio divides mean agent seconds by the matched TA mean (51.969 s) on RTX A6000 GPUs. This is a development comparison. Use [Stage 5](../../official/README.md) for the official evaluation.

| Arm | Change from reference | Mean peak boxes | Paired change [95% interval] | TA time |
|---|---|---:|---:|---:|
| baseline | TA, 16 candidates, terminal distance | 1.343 | — | 1.000× |
| alpha16 | Baseline + equal weight on terminal and minimum distance | 1.450 | +0.107 [−0.007, +0.220] | 1.058× |
| alpha16_clip | Clip before prediction | 1.457 | +0.007 [−0.090, +0.107] | 1.060× |
| alpha50_c128 | Increase from 16 to 128 candidates | 1.633 | +0.177 [+0.003, +0.347] | 1.647× |
| probe128 | Add probe-based release scoring | 1.640 | +0.007 [−0.023, +0.037] | 1.633× |
| alpha50_grad_release_c128 | Refine top two with action gradients | 1.663 | +0.023 [−0.120, +0.163] | 1.929× |
| diversity_only | Add diversity to top-two refinement | 1.673 | +0.010 [−0.113, +0.137] | 1.927× |
| memory_only | Add failure memory to top-two refinement without diversity | 1.597 | −0.067 [−0.170, +0.037] | 1.932× |
| diverse_memory | Add memory to diversity_only | 1.683 | +0.010 [−0.110, +0.133] | 1.923× |

Each row through diversity_only compares with the preceding row. The last two branch as labeled. Changes use unrounded means. Paired intervals resample whole scenes with their three seeds. Increasing the candidate pool had the largest incremental gain. The final arm gained 0.340 [+0.187, +0.493] over TA but only 0.020 [−0.103, +0.147] over ordinary top-two refinement. The experiment does not establish a separate benefit for each addition. This is a staged ablation with a factorial comparison of the last two changes. Multiple comparisons and tuning on validation scenes limit inference.

## Failure analysis

The final arm peaked at zero, one, two, three and four boxes in 40, 95, 102, 46 and 17 episodes respectively. Of 260 episodes reaching one box, 165 reached two (63.5%). Only 63 of 165 reached three (38.2%). Memory alone reduced the mean relative to top-two refinement. Penalizing a repeated action may discard a useful retry, a hypothesis the peak counts cannot establish. [The larger diversity comparison](../components900/README.md) also shows why a small screen can overstate performance.

## Verify and reproduce

From the repository root run `python experiments/results/final-ablation/verify.py` with Python 3. It checks all 2,700 rows, all scene and seed pairs, peak counts, conditional progression, means, paired differences and timing ratios. Intervals come from the archived cluster report. The CSV source column identifies the originating manifest. The original orchestration script final_ablation.py needs the cluster snapshots and saved runs. Jobs 187303 and 187304 ran the workers and report. We reused 171 matching plain c128 records, ran the remaining 129 plus three 300-episode arms, and reused all five other arms including TA.

For independent reruns use the course GPU environment, assets from [the frozen planner instructions](../../official/README.md), one visible GPU with matching EGL device, and these commands. The loop skips the saved TA arm. The replay wrapper uses the evaluator's run_episode and the exact configurations and scene list in report.json. It uses the component study's TrioAgent with imports redirected to the identical frozen dependencies. It was syntax and CLI checked. The archived numbers come from the original distributed jobs. Timing guards can alter actions across runs.

```bash
export PYTHONPATH="$PWD" POLICY=p/policy.pt WORLD_MODEL=w/model.pt GOALS=g/goals.npz
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1
mkdir -p replay-a
for arm in alpha16 alpha16_clip alpha50_c128 probe128 alpha50_grad_release_c128 diversity_only memory_only diverse_memory
do
  python experiments/results/final-ablation/replay.py "$arm" "replay-a/$arm.csv"
done
```

## Provenance and disclosure notes

The TA policy, world model and goals stayed fixed. The probes used simulator-derived labels offline from one released demonstration shard, with 120 fitting and 32 calibration scenes excluding all 300 validation scenes. Online decisions used images, supplied goals, model predictions and action history. No simulator state, scene reconstruction or scripted controller was used in the planner. See [probe provenance](../benchmark-900/README.md), [Experiment B](../compute-ablation-35/) and [frozen commit](https://github.com/amitr24/cis6280-block-stacking/tree/34f90ce059daceb3a4851074bcf5eb11e13607b3).

AI use for the planning experiments included Claude for earlier planner implementations and cluster experiments, and OpenAI Codex for literature review, experimental design, planner and job code, debugging, analysis, verification and documentation. The report authors should account separately for their writing and any additional tools.
