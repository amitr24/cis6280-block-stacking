# Planning experiment status

**Performance target clarified by Amit: 2.00 mean peak boxes on the full
300-scene × three-seed evaluation, within 3× baseline mean agent_s.**
The previously supplied 1.71 value is a grading threshold. Earlier references
to 2.00 as aspirational are superseded by this clarification.

**Live check, December 12 around 10:58 a.m. Eastern.** Recovery pilot 184995
has 45/72 completed episodes and the extra-sampling pilot 185004 has 20/24.
Both smoke jobs passed and neither pilot has recorded failed attempts.
Across the four scenes with all three seeds finished for every arm, means are
baseline 1.33, historical alpha50 2.08, recovery16 2.17, recovery48 2.17.
Compute ratios on those identical 12 episodes are 1.00, 1.06, 1.05 and 1.09.
These partial results do not establish an official benchmark score. Recovery
has added one peak box across those 12 episodes relative to alpha50, while
the larger pool has added none relative to recovery16. Complete pilot reports
are still pending. All arms use the verified TA policy.

**Latest update, December 12:** The 840-episode screen and its continuation were
stopped. A 72-episode recovery pilot now takes priority, with baseline and
historical alpha50 as controls. Jobs 184994 (smoke), 184995 (pilot), and 184996
(recommendation) use `runs/plan3-recovery`. Budget roughly 20–30 minutes from
worker start, plus queue time. The earlier schedule below is archived.

Snapshot: December 12, 2026, approximately 10:30 a.m. America/New_York.
This file is a saved snapshot, not a continuously updating connection. Ask for
"experiment status" in this chat for a fresh cluster check and refreshed snapshot.

## Current state

- Production GPU smoke job **184982 completed successfully** in 5m33s.
- **All four screen workers 184983_0..3 are running** on allocated A6000s.
- Screen target: **840 episodes**, 14 configurations x 20 unused scenes x seeds 0/2/3.
- Continuation **184984** waits for all four workers to succeed, then advances stages.
- No new screen performance conclusion is available yet.

## What has actually run

1. Independent research/code review, followed by review of the implementation and stage orchestration.
2. Thirteen CPU contract tests, passed locally and on the cluster.
3. Direct stand-in comparisons with historical alpha50/skip48 implementations: exact actions for 55 decisions each.
4. Read-only exposure audit of 3,754 archived JSON reports. Selected 20+50 disjoint unused scenes from the EXISTING frozen goals file; no new goals generated.
5. Released-weight GPU check: new terminal scorer exactly matched official actions and terminal scores on five supplied frames.
6. Real simulator pilots for all 14 presets: baseline and alpha50 full 1,795-step episodes, others 400-step compatibility checks, on an already-used scene. These are excluded from research comparisons.
7. The paired screen is now running. Confirmation, scaling and final evaluation have not run yet.

## Upcoming stages and time estimates

Estimates use observed full-pilot wall times of 62.3s baseline and 65.8s alpha50,
four GPUs, and allowance for heavier populations and overhead. They are provisional;
queue delays, scene variation, retries and final candidate choice can change them.

| Stage | Episodes | Estimated runtime after it starts |
|---|---:|---:|
| Screen: 14 presets, 20 scenes, 3 seeds | 840 | 4–6 hours |
| Confirmation: 3 controls plus up to 3 methods, 50 fresh scenes | 450–900 | 4–6 hours at maximum size |
| Scaling: selected objective at 16/32/64 candidates, fixed controls | up to 900 | 5–8 hours |
| Official benchmark: 300 scenes x 3 seeds for each retained config | 2,700–3,600 | 13–22 hours |

Total budget estimate: roughly 26–42 hours plus queues, not a completion guarantee.
At this snapshot, the first screen is expected around Saturday afternoon, with the
full pipeline potentially finishing Sunday afternoon through early Monday.
Each worker has a 20-hour limit; a long final batch may require a scheduler time
extension/resubmission. Failed/time-limited shards block downstream selection.

## How to judge direction

- **Stage 1 is a filter:** positive paired gain, complete coverage and <=3x compute
  qualify methods for confirmation. Ranking alone is not proof.
- **Stage 2 is the main direction check:** compare the same scene/seed pairs against
  official baseline and both alpha controls. Look for repeated gains on new scenes,
  scene-bootstrap uncertainty, seed consistency, and improvements in >=2 / >=3
  stacks and conditional progression. A larger mean with a wide CI is still uncertain.
- **Mechanism matters:** compare alpha50_legacy against clip_only to separate scoring
  from clipping; compare consensus32 against terminal32 to separate consensus from
  candidate count. Historical alpha50 is called alpha50_legacy in this round.
- **Actual success:** full 900-episode mean >=1.71 with <=3x same-GPU compute.
  >=2.00 remains aspirational. No evidence yet establishes either target is reachable
  through this scoring round.
- Automatic continuation follows an empirical selection rule. It does not certify
  significance. Flat/negative confirmation would be a reason to reconsider the
  direction, even if the pipeline can continue with baseline as fallback.

## Latest verified prior evidence

The completed historical Stage 2 had 120 episodes/config: alpha50 1.59 versus
baseline 1.43, paired gain +0.17 [−0.01,+0.34]; skip48 1.57, gain +0.14
[−0.01,+0.28]. Both CIs include zero. Their advanced implementation also changed
clipping, which is why the new screen includes matched controls.

## Where the data lives

- Cluster base: /mnt/nlpgpu-io1/data/amitr24/cis6280
- Frozen production checkout: plan3-r1-repo
- Current outputs: runs/plan3-screen-r1
- Future outputs: runs/plan3-confirm-r1, plan3-scaling-r1, plan3-final-r1
- summary.json/CSV: completion counts, means, paired CIs, timing, distributions
- episodes/: raw, immutable per-episode records; failures/: retained failed attempts
- next_stage.json / selected.json: later job IDs and selection decisions
- Final completion marker: runs/plan3-pipeline-complete.json

Local decisions and instructions: [CIS6280_EXPERIMENT_HANDOFF.md](CIS6280_EXPERIMENT_HANDOFF.md).
Reusable SSH: `ssh -o BatchMode=yes cis6280-nlpgpu 'squeue -u "$USER"'`.

Latest completed comparison, December 12 around 11:13 a.m. Eastern. All 96
pilot episodes completed. Baseline scored 1.333, alpha50 1.458, recovery16
1.458 and recovery48 1.458. Recovery tied alpha50 with paired CI [-0.125,0.125].
The new 48-episode comparison of alpha50_c64 and alpha50_context is queued
as jobs 185030/185031/185032. Earlier partial means above are superseded.

Three-hour research batch. The completed 64-candidate tuning comparison reached
1.583 at 1.143× baseline versus alpha50 at 1.458. Pessimistic context scored
1.333 at 1.604×. Warm-start MPC is screening on 12 unused scenes. The validation
selector (185057) will send at most one challenger and both controls to another
12 unused scenes. The standalone A6000 profile measured 62.43 ms rollout and
50.72 ms policy sampling per decision. See handoff Entry 9 for details.

Quarter benchmark approved by user. Locked a uniform random sample of 75 from
125 eligible unused development scenes, draw seed 628075, before validation
results. Excluded documented prior exposures and all reserved confirmation
scenes. Use all three policy seeds, 225 episodes per planner. Scheduler job
185066 waits for the validation selector, then queues the benchmark launcher
behind the validation report. The launcher freezes the highest-scoring
compute-eligible planner from complete validation and measures it against the
same-sample baseline. Outputs: runs/plan3-sample75. A sampled estimate does
not complete the full 300-scene protocol.
