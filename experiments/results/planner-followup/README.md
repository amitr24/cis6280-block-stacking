# From the demo-trained planner to diversity and failure memory

**December 14, 2026 · Completed validation runs** · [Summary CSV](summary.csv) · [Episode records](episodes.csv) · [Full comparison](reports/trio900.json) · [Component comparison](reports/components100.json)

The highest completed 900-episode mean in this snapshot is **1.7078 peak boxes** for `diverse_memory`, at **1.926× TA planning time**. It scored 1,537 total peak boxes across 900 episodes. An exact mean of 1.71 requires 1,539 and the 2.00 target requires 1,800. The unrounded result is below both thresholds.

## What changed

### Starting point · demo-trained top two

The [original demo planner](../benchmark-900/README.md) uses the frozen TA diffusion policy to sample 128 sequences of 16 blocks. The frozen world model predicts the camera latent for each block. For squared distance to the active subgoal, Alpha50 averages the last distance and the lowest distance anywhere along the trajectory.

Every fourth planning decision, subject to a rolling timing guard, the planner refines the two lowest-cost sequences. It takes one RMS-normalized action gradient step of size 0.025 on the first four blocks and keeps both the originals and the proposals. When the observed holding score is at least 0.6, the planner reranks using the first four predicted blocks. It penalizes early release and rewards a predicted stack increase sustained across two blocks with the hand free at the later block. It executes one block of five controls, observes the next frame and replans.

The grasp/count and release-readiness readouts were fit on 120 released demonstration scenes and checked on 32 separate scenes. All 300 official scenes were excluded from probe training and calibration. The following changes use the same readouts, TA policy, world model, goals, task, horizon and peak-box metric. No simulator state or future observations are used for action selection.

### Highest full mean · `diverse_memory`

This branch makes two changes to the starting point. **The gradient still minimizes Alpha50.** The original release-readiness adjustment still applies at final ranking.

1. **Refine two different approaches.** Keep the best Alpha50 sequence as the first refinement candidate. Among the top 16, measure the mean squared difference from its first four standardized action blocks. Multiply each distance by a rank weight decreasing linearly from 1.0 to 0.25. Refine the sequence with the largest weighted distance as the second candidate. This replaces the automatic choice of the runner-up, with the same two gradient proposals.
2. **Discourage repeating stalled actions.** While the hand appears empty and the active goal stays the same, retain nine observed goal distances and the eight intervening executed blocks. If none of the eight later distances improves on the first by more than 8%, apply a small penalty to sequences whose first block resembles a recently executed block. The penalty is 0.10 times the score interquartile range times an exponentially decaying similarity. Similarity uses the nearest squared action distance scaled by the candidate median. A grasp or goal change clears the history. This is a stall heuristic, not a simulator label for a failed grasp.

The 900 episodes recorded 57,812 refinement events and 80,084 decisions with a memory penalty. These are decision counts, not independent failures. No extra diffusion samples are needed for either change.

### Other branches tested

- **Release-aware gradients** (`release_grad`) add a differentiable reward for stable placement and a penalty for premature release to the gradient update while carrying. The final ranking still uses the original release check. [Earlier seven-way screen](../variants-100/README.md) · [Full validation](../variants-900/README.md)
- **Switch after two** (`switch_two`) enables release-aware gradients after two consecutive observed count estimates of at least 1.5. The switch stays on for the episode. It switched in 215 of 300 episodes and actually applied a release update in 122.
- **Line search** (`line_search`) tries step sizes 0.005, 0.015, 0.025, 0.05 and 0.075 using the same gradient for each of the two candidates. The original pool remains eligible.
- **Component tests** retain only the diverse second candidate, only the stall penalty, or both plus release-aware gradients. All retain the original demo planner's final release scoring.

## Full validation

Each method covers the same 300 scenes and seeds 0, 2 and 3. Conversion means the fraction reaching the higher peak among episodes that reached the lower one.

| Planner | Mean peak | 1 → 2 | 2 → 3 | Reached 4 | TA time |
|---|---:|---:|---:|---:|---:|
| Demo top two | 1.6911 | 65.1% | 36.1% | 38 | 1.927× |
| Release-aware gradients | 1.6989 | 63.2% | 41.7% | 41 | 1.927× |
| Diversity + memory | **1.7078** | 64.7% | 40.8% | 52 | 1.926× |

Against the demo planner, diversity + memory gained **0.0167** boxes (paired 95% interval −0.0578 to +0.0900). Against release-aware gradients it gained **0.0089** (−0.0656 to +0.0833). These data do not establish a reliable advantage over either. Relative to the demo planner, 20 more episodes reached three and 14 more reached four, while 10 fewer reached one and 9 fewer reached two. The net difference is 15 peak boxes.

Of 583 saved TA records, 193 scenes have all three seeds. On those **579 matched episodes**, diversity + memory scored **1.6926 vs 1.3437**, a gain of **0.3489** (+0.2383 to +0.4577). Mean planning time was 100.13 s vs 51.99 s on matched RTX A6000 runs. Compute ratios use the ratio of matched mean `agent_s` values. The four incomplete TA records remain in the CSV and are excluded from paired comparisons.

The full run reused the 300 selection episodes. On the **600 episodes outside that screen**, diversity + memory scored 1.7200, release-aware gradients 1.7183 and demo top two 1.7050. These are validation scenes and may have appeared in other experiments. No hidden test results are available.

## Two screens on the same 100 scenes

| Method | Mean peak over 300 episodes | 1 → 2 | 2 → 3 |
|---|---:|---:|---:|
| Diversity + memory | **1.6833** | 63.5% | 38.2% |
| Diversity only | 1.6733 | 63.5% | 34.1% |
| Demo top two | 1.6633 | 66.7% | 33.7% |
| Release-aware gradients | 1.6600 | 64.8% | 39.6% |
| Memory only | 1.5967 | 61.4% | 34.0% |
| Switch after two | 1.5767 | 60.2% | 34.6% |
| Release gradients + diversity + memory | 1.5700 | 58.6% | 38.0% |
| Line search | 1.5467 | 60.4% | 38.4% |
| TA baseline | 1.3433 | 37.0% | 28.0% |

[Diversity + memory won the first screen](reports/trio100.json). [Diversity alone led the three new component tests](reports/components100.json), 0.0100 behind the existing combination (−0.1333 to +0.1100). Each report selects among new methods below 3× compute, so a screen winner can trail an existing control. All three components together reduced one-to-two conversion on this sample. The screen cannot establish which component caused the small full-validation gain.

## Earlier completed experiments

| Question | Evidence |
|---|---|
| Does refining more candidates help? | [24-scene comparison](reports/demo-gradient-width24.json) and [35-scene sweep](../compute-ablation-35/README.md). Full means were [1.6744 for 128/top 4](reports/demo-c128-grad4-900.json), [1.6433 for 128/top 8](reports/demo-c128-grad8-900.json) and [1.6633 for 192/top 4](reports/demo-c192-grad4-900.json). |
| Does rewarding placements more help? | [24-scene lookahead and reward screen](reports/demo-placement24.json). On [35 other scenes](reports/placement-stages35.json), increasing the placement weight from 0.02 to 0.08 for the second box scored 1.7905, for the third 1.6190, versus 1.7714 for the matched demo planner. |
| Do fresh continuations help? | [Always-on hybrid](reports/probe-continuation18.json) and [switching to the hybrid at an estimated three boxes](reports/probe-switch18.json). The latter's 1.9444 on 18 scenes fell to [1.6689 on all 900 episodes](reports/probe-switch900.json). |

## Recheck the numbers

Run `python verify.py` from this directory with Python 3. It uses the standard library to rebuild [summary.csv](summary.csv) from [episodes.csv](episodes.csv), check unique study/planner/scene/seed keys and verify reported means and paired timing where available. Filter by study before aggregating. Reused controls and selection episodes appear in multiple studies. The [source manifest IDs](sources.json) identify the originating runs.

Reports use 10,000 bootstrap draws of whole scenes, preserving the three seeds together. Intervals describe paired changes and do not correct for choosing among multiple variants. Compare each method to controls on the same scenes. This snapshot includes only completed studies.
