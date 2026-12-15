# Placement-triggered planner

The [report-ready Methods text](METHODS.tex) describes the placement planner that scored **1.673 mean peak boxes** on 900 validation episodes at **1.86× matched TA compute**. The configuration is 128 candidates with up to 47 scheduled and 16 reserved refinement attempts. Results use the benchmark peak count. Compute uses 579 saved matched episodes on RTX A6000s for the full comparison.

| Run | Episodes | Planner | Mean peak boxes | Matched reference |
|---|---:|---|---:|---:|
| Full | 900 | Placement-triggered | 1.673 | 1.617 evenly spaced |
| Pilot | 96 | Placement-triggered | 1.792 | 1.521 evenly spaced |
| Pilot | 96 | Proposal acceptance | 1.542 | 1.521 evenly spaced |
| Pilot | 96 | Placement plus acceptance | 1.708 | 1.792 placement |
| Pilot | 96 | Third-box candidate expansion | 1.583 | 1.604 placement |
| Pilot | 96 | Subgoal lookahead | 1.646 | 1.604 placement |

The lookahead gain is +0.042 boxes (paired 95% scene bootstrap interval −0.177 to +0.271) at 1.82× TA compute on 42 matched episodes. The lookahead and third-box pilots use a different 32-scene subset from the placement and acceptance pilots. Compare each with its own matched control. The `acceptance` key in the expansion pilot's raw summary refers to that pilot's candidate-expansion arm.

The `episodes` folders contain unchanged evaluator JSON content with shortened filenames. The `source` folders and `launch` patches record changes relative to frozen commit `34f90ce059daceb3a4851074bcf5eb11e13607b3`. For the 900-episode placement run, apply `launch/placement.patch` and copy `source/placement32-repo/{fixed_budget,placement_budget}.py` into `experiments/official` in a separate checkout of that commit. Use the frozen policy, world model, and goals from the [Stage 5 instructions](../../official/README.md). Set `PLACEMENT_OUT` to an existing output directory for the trigger logs. Use the Stage 5 evaluate.py command with the config from `experiments/official/config.json` plus `"reserve":16`. The distributed launch in `launch/placement900-all-fresh.sbatch` records the exact partitions used. These are post-freeze validation experiments.


The [full third-box expansion](third-box-900/comparison.json) scored **1.659** over 900 episodes at **1.88× TA compute**, versus **1.673** for placement alone. Its paired change was −0.014 boxes (95% interval −0.033 to +0.004), with 579 matched timing episodes.

## Experiment B · Score versus compute

The [curve](experiment-b/score_vs_compute.png), [matched results](experiment-b/comparison.json), raw evaluator reports, and reproduction scripts are available in the experiment-b folder. All configurations scored the same 96 episodes (32 scenes and seeds 0, 2 and 3), with timing computed on 42 matched TA episodes. The placement sweep varied candidate count at width two and varied refinement width at 128 candidates.

| Candidate count | Width | Mean peak boxes | TA compute |
|---:|---:|---:|---:|
| 16 | 2 | 1.740 | 1.26× |
| 32 | 2 | 1.708 | 1.27× |
| 64 | 2 | 1.615 | 1.39× |
| 128 | 2 | 1.604 | 1.83× |
| 192 | 2 | 1.688 | 2.24× |
| 128 | 4 | 1.521 | 1.83× |
| 128 | 8 | 1.646 | 1.81× |

The 16-candidate arm had the highest mean on this screen. Its paired difference from the 128-candidate width-two reference was +0.135 boxes (95% scene-bootstrap interval −0.167 to +0.438). All points were within the 3× limit. Timing differences include the effect of the placement trigger firing at different decisions. This is a targeted sweep on a validation subset.

## Experiment A · Deterministic ablation

The [paired results](experiment-a/comparison.json), original episode reports, and reproduction source cover the same 96 episodes across all arms. Each gradient arm uses a deterministic allocation of attempts. The TA architecture was evaluated afresh to complete the matched performance sample. Compute ratios divide by the separately saved TA timings on the 42 common episodes with timing records. The fresh base arm used 0.82× that saved reference.

| Arm | Mean peak boxes | TA compute |
|---|---:|---:|
| Base | 1.469 | 0.82× |
| Alpha50 | 1.698 | 1.05× |
| Alpha50 + clipping | 1.510 | 1.06× |
| Increase clipped pool to 128 | 1.615 | 1.61× |
| Add probe scores | 1.656 | 1.60× |
| Add 47 fixed top-two gradient attempts | 1.510 | 1.81× |
| Fixed gradients + diversity | 1.604 | 1.81× |
| Fixed gradients + memory | 1.354 | 1.81× |
| 47 fixed attempts + diversity and memory | 1.594 | 1.82× |
| 63 fixed attempts + diversity and memory | 1.531 | 1.89× |
| 47 fixed plus up to 16 placement-triggered attempts | 1.604 | 1.83× |

On this subset, Alpha50 gained 0.229 boxes over base (95% paired scene-bootstrap interval +0.042 to +0.417). Clipping reduced the score by 0.188 boxes after Alpha50 (−0.344 to −0.031). The placement trigger gained 0.010 boxes compared with the 47 fixed attempts (−0.073 to +0.094) and 0.073 compared with the 63 fixed attempts (−0.167 to +0.313). The placement and 63-attempt controls reuse the exact matching episodes from the full validation runs. See the placement-900 and evenly-spaced-900 folders for those original reports.

## Full subgoal lookahead

The [full subgoal lookahead run](lookahead-900/comparison.json) scored **1.684** versus **1.673** for placement alone across the same 900 episodes. The paired gain was +0.011 boxes (95% scene-bootstrap interval −0.064 to +0.089). Both used 1.86–1.87× the saved TA compute on 579 matched episodes. The folder contains the original evaluator JSONs and reproduction files.

## Subgoal lookahead in Experiments A and B

The [extended Experiment A table](experiment-a/comparison_with_lookahead.json) compares placement with and without lookahead on the identical 96 scene-seed pairs. The [extended Experiment B data](experiment-b/comparison_with_lookahead.json) show the same variant as a separate point on the [score-versus-compute curve](experiment-b/score_vs_compute.png), with 128 candidates and refinement width two. The point is separate from the candidate and width sweeps.

On the paired subset, lookahead scored **1.646 mean peak boxes at 1.82× TA compute**, versus **1.604 at 1.83×** for placement alone. The paired gain was **+0.042** boxes (95% scene-bootstrap interval −0.177 to +0.271), with compute measured on the same 42 episodes. Of 51 lookahead episodes that reached two boxes, 18 reached three. For placement alone, 17 of 52 reached three. The separate 900-episode evaluation is linked above. Its numbers do not enter the 96-episode curve or ablation.

The lookahead bonus reuses the rollout latents for ranking. The current observation must be within 0.75 times the active subgoal's squared latent spacing. A candidate must predict reaching the current subgoal within 0.5 times that spacing before a later frame can earn credit for getting closer to the next supplied subgoal. We normalize that progress by the squared distance between the two goals and cap it at one. The maximum score reduction is 0.10 times the active subgoal spacing. The advancement rule and gradient objective remain the same.
