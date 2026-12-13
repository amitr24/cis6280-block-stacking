# Full benchmark results

The strongest of the two completed 900-episode runs was **alpha50 c128 with one action-gradient step and demo-trained release scoring**. It averaged **1.691 peak boxes** at **1.93×** the TA planner's mean planning time on matched episodes. The run stayed under the 3× cap and finished below the 1.71 full-points threshold and the 2.00 project target.

The evaluation used the unmodified TA episode loop and the released policy, world model, and supplied goals. Each planner ran all 300 official validation scenes with policy seeds 0, 2, and 3. Each episode contributes the highest stack it reaches in the goal zone. The saved TA baseline has 583 episodes. The paired baseline comparison uses the 193 scenes with all three seeds, totaling 579 episodes.

| Planner | Episodes | Mean peak boxes | Seed 0 | Seed 2 | Seed 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Demo-trained release scoring + c128 gradients | 900 | **1.691** | 1.733 | 1.693 | 1.647 |
| c128 adaptive gradients | 900 | 1.676 | 1.620 | 1.727 | 1.680 |

| Matched comparison | Episodes | Demo-trained planner | Reference | Paired gain (95% scene-bootstrap interval) |
| --- | ---: | ---: | ---: | ---: |
| Saved TA baseline | 579 | 1.677 | 1.344 | +0.333 (+0.228 to +0.440) |
| Adaptive gradients | 900 | 1.691 | 1.676 | +0.016 (−0.061 to +0.094) |

The demo-trained planner used 100.2 seconds of planning per episode versus 52.0 seconds for the TA planner on the paired scenes. Planning time was essentially identical to adaptive gradients on the full run. The gain over the TA baseline is clear on the matched subset. The small difference versus adaptive gradients remains inconclusive, and that comparison changes both the probe training data and the way the planner uses the probes.

## How the demo-trained planner works

1. **Generate and score proposals.** At each decision, the frozen TA diffusion policy generates 128 candidate sequences of 16 action blocks. One block contains five control actions. The frozen JEPA predicts each sequence in latent space from recent camera frames and executed actions. If $d_t$ is squared latent distance to the active supplied subgoal after predicted block $t$, alpha50 assigns the cost $0.5d_{16} + 0.5\min_t d_t$. The TA goal-advancement rule uses the observed latent and the distance between adjacent supplied goals.
2. **Refine two candidates.** Every fourth planning decision, subject to a rolling latency guard, the planner selects the two lowest alpha50 costs. It differentiates alpha50 through a frozen-model rollout with respect to the first four action blocks, takes one bounded, RMS-normalized gradient step, and clips to the valid action range. It rolls out the adjusted candidates and adds them to the original pool. Model and policy weights remain frozen. The policy uses its standard diffusion sampling to create the original candidates. Candidate refinement uses the gradient step alone.
3. **Rerank for placement.** Two linear readouts consume the 192-dimensional frozen-model latent. One predicts whether the hand is holding a box and the current stack count. The other predicts whether the held box is near the goal and high enough above the stack. When the observed holding score is at least 0.6, the planner inspects the first four predictions. It penalizes a predicted drop in holding probability when the preceding state scored poorly on release readiness, and rewards a predicted stack-count gain that persists across two blocks with the hand predicted empty at the later block. The cost adjustment is $0.08$ times the early-release penalty minus $0.02$ times the stable-placement reward, scaled by the finite candidate pool's interquartile cost range. The planner executes only the winning first block and replans from the next camera observation.

The implementation uses the `alpha50_grad_release_c128` preset and the `RefineAgent` scoring and refinement path. The archived evaluation snapshot also applied a rolling mean refinement latency guard of 0.28 seconds per planning decision. [Planner preset](../../nlpgpu/plan3/configs.py) · [Scoring and refinement](../../nlpgpu/plan3/probe_refine.py)

## Probe training and calibration

The probes were fit on 120 scenes from the training split of a single pinned released noisy-demonstration shard. Another 32 scenes from that shard's test split were reserved for calibration checks. All 300 official scene IDs were explicitly excluded from both. The older adaptive-gradient probe used 38 official scenes for fitting and another 10 for validation. The accompanying summary includes its results outside those splits.

The grasp/count readout uses ridge regression. Release readiness uses class-balanced ridge regression on frames with a held box. Archived contact and support fields provide grasp and tower labels. The release-readiness label uses the held box's position and clearance over the current tower. Those simulator-derived fields were used offline on demonstration scenes. Evaluation uses camera latents, the supplied goals, and frozen model predictions as planner inputs.

We validated the readouts on observed latents and on predictions one, four, and eight blocks ahead using recorded demonstration actions. At eight blocks, grasp precision was 95.8% and recall was 91.8%. Rounded stack-count accuracy was 83.1%. Release-readiness recall and specificity, conditional on a held box, were 96.5% and 96.6%. These readout results describe the demonstration domain. The closed-loop benchmark above measures the planner's action choices. [Released dataset](https://huggingface.co/datasets/YongYong/cis6280-stack-datasets-v2)

## Files and checks

- [`episodes.csv`](episodes.csv) contains 2,383 measured records. Pair rows by `scene_seed` and `policy_seed`. For the TA comparison, retain scenes with all three seeds present for both planners. Compute the planning-time ratio by dividing mean `agent_s` on those pairs.
- [`summary.json`](summary.json) contains the exact means, score histograms, confidence intervals, scene IDs, seed order, frozen asset hashes, probe and shard hashes, and hardware details. The confidence intervals resample whole scenes, preserving the three seed results for each scene.
