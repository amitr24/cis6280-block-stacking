# Compute sweep and ablation on 35 scenes

**192 candidates with gradients on the top four** led Experiment B at **1.829 mean peak boxes** and **2.46× TA planning time**. It beat the TA planner by **0.543 boxes** on the same 105 episodes (95% scene-bootstrap interval **+0.229 to +0.867**). No setting reached the **2.00** target. The strongest cheaper setting was **64 candidates / top four**, at **1.714 boxes** and **1.60× TA compute**.

![Experiment B score versus TA planning time for three gradient widths](score_vs_compute.png)

## B. Score vs. compute

Each of the 15 settings ran **35 scenes with seeds 0, 2, and 3**. Only the proposal pool size and number of proposals refined varied. The released world model, diffusion policy, supplied goals, demo-trained probe weights, and evaluation protocol were fixed. The 192-candidate arms used their established 0.36-second refinement latency guard. The other counts used 0.28 seconds. Compute is measured mean `agent_s` divided by the saved TA mean on the same episodes.

| Candidates sampled | Refine top 2 | Refine top 4 | Refine top 8 | TA compute range |
| --- | ---: | ---: | ---: | ---: |
| 16 | 1.552 | 1.543 | 1.495 | 1.49× |
| 32 | 1.371 | 1.448 | 1.476 | 1.50× |
| 64 | 1.552 | 1.714 | 1.571 | 1.60–1.61× |
| 128 | 1.543 | 1.629 | 1.638 | 1.92–1.93× |
| 192 | 1.648 | **1.829** | 1.686 | 2.46–2.47× |

The 35-scene sample includes 24 scenes from the earlier gradient-width screen and 11 additional scenes drawn from the saved TA cohort. B reused 249 exact planner episodes. On the 11 additional scenes, **64 / top eight** scored **1.939**, and **192 / top four** scored **1.606**. The selected configuration led on the full 35-scene sweep. The full benchmark is the broader test.

## A. Component ablation

A used the same scenes and seeds. Each successive row adds one component. The first custom arm changes both the score to alpha50 and pre-rollout action clipping relative to the TA planner. Clipping is fixed across the custom arms. The probe-only and gradient arms use the same alpha50 objective and release scoring. The gradient arm reuses the winning B results.

| Step | Mean peak boxes | Paired gain vs. previous step (95% CI) | TA compute |
| --- | ---: | ---: | ---: |
| Saved TA planner | 1.286 | — | 1.00× |
| Alpha50 at 16 candidates, with clipping | 1.305 | +0.019 (−0.143 to +0.171) | 1.07× |
| Increase to 192 candidates | 1.562 | +0.257 (+0.019 to +0.505) | 2.06× |
| Add demo-trained release scoring | 1.562 | +0.000 (−0.029 to +0.029) | 2.07× |
| Refine the top four with gradients | **1.829** | **+0.267 (+0.057 to +0.467)** | **2.46×** |

Adding gradients increased the fraction of two-box episodes that reached three from **14 of 53** to **31 of 62**. The ablation used the same scenes as selection, so these estimates describe the sweep sample.

## Data

- [Episode records](episodes.csv) contain 1,995 rows: 1,575 B results, 315 nonduplicate A results, and 105 saved TA results.
- [Curve data](score_vs_compute.csv) gives all 15 settings and the saved reference.
- [B report](experiment_b.json), [A report](experiment_a.json), and the [locked design](design.json) record the exact statistics, scene IDs, seed order, input checksums, and configurations.
