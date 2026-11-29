# Training-track experiments: four-box stacking

Our work on top of the CIS 6280 final project (training track). Everything outside `experiments/`
and `results/` is the course repository at commit `9540172`, plus the changes listed under
"Code changes". Full write-up of the plan and every round:
https://claude.ai/artifact/8HK5tt4djabagGTry4SqcN

## Best result so far

Policy `df-c2-state-s0.04-20k`: diffusion-forcing policy (Stage 3) with 2 frames of latent context
plus the agent's own commanded hand state, trained 20k steps on the released derived caches.
Frozen released world model (`jepa/smwm-c3/model.pt`) and subgoals.

| Config (first 100 val scenes, seed 0) | Mean boxes | >=1 | >=2 | >=3 | All 4 |
| --- | --- | --- | --- | --- | --- |
| With planner (`--kind goal`, 16 candidates, tau 0.25) | **1.64** | 92% | 49% | 18% | 5% |
| Policy only (`--kind df`) | 1.41 | 87% | 37% | 15% | 2% |

These are development numbers, not the official 300 scenes x seeds 0, 2, 3 (see "Still to do").

## All policy variants (100 val scenes, seed 0, policy only, 20k steps)

| Policy | Mean boxes | Paired vs 2 frames (95% bootstrap CI) |
| --- | --- | --- |
| 2 frames + state | 1.41 | +0.07 [-0.17, +0.31] |
| 2 frames + state + last 2 action blocks | 1.40 | +0.06 [-0.17, +0.29] |
| 2 frames + state + DAgger (15% of each batch) | 1.39 | vs 2 frames + state: -0.02 [-0.25, +0.21] |
| 2 frames | 1.34 | baseline |
| 4 frames | 1.13 | -0.21 [-0.38, -0.04] |
| 2 frames + state + DAgger (50% of each batch) | 1.07 | vs 2 frames + state: -0.34 [-0.59, -0.10] |
| 1 frame | 0.95 | -0.39 [-0.59, -0.19] |

Reports written by `evaluate.py` for every row are in `results/eval/`.

What we learned:

- The released student fails mostly by stalling (40% of episodes make no grasp attempt for 300+ steps
  after their last progress; `results/plots/triage_3_why_stopped.png`). Two frames of context and the
  commanded-state input cut stalls to 28-32%.
- The extra attempts then fail on precision: every student places boxes about 14.5 mm off centre
  (privileged teacher 9.7 mm, scripted controller 4.7 mm), and towers collapse more.
- DAgger (student drives, privileged BC teacher labels; 800 episodes, beta 0.3) did not help:
  at 50% of each batch it overfit the 285k new frames; at 15% it was neutral.
- Training longer gives little: 20k to 30k steps moved the 1-frame policy from 0.98 to 1.02.

## Code changes

| File | Change |
| --- | --- |
| `assignment/training/training/policy.py` | Optional inputs: `history` (past executed action blocks) and `state` (commanded actuator targets rebuilt from the agent's own actions, plus elapsed time); `LatentData` reads `labels.f32` targets when present; `MixedData` mixes caches at fixed shares |
| `assignment/training/training/train_policy.py` | Flags `--history`, `--state`, `--history-dropout`, `--extra-cache CACHE,LATENTS,SHARE`, `--init`; falls back to CPU |
| `assignment/training/planning/agent.py` | Agents track their own executed blocks and feed history / state to policies that use them |
| `assignment/training/data/collect_dagger.py` | New: DAgger collector (student drives, teacher labels, per-frame box counts) |

Policies trained without the new flags (including the released ones) load and behave exactly as before.
`experiments/repo_patch/action_history.patch` is the same change as one patch against `9540172`.

Disclosures: the state input uses only the agent's own commands plus fixed hand constants read from
the simulator at reset (nominal start targets, actuator limits, action scale). DAgger used the
privileged BC teacher (`bc/step-050000.pt`) and 800 extra episodes; it is not in the best config.
All development comparisons used the first 50-100 of the 300 official val scenes.

## How to run (Modal)

`experiments/cis6280_modal.py` is a Modal app (`cis6280-stacking`, volume `cis6280-data`). It clones
the course repo at `9540172` and overlays `experiments/repo_patch/`, so run it from `experiments/`.

```bash
pip install modal && python -m modal setup
cd experiments
modal run cis6280_modal.py                                   # smoke test, 4 scenes
modal run cis6280_modal.py::download_data                    # derived caches + goals into the volume
modal run --detach cis6280_modal.py::pipeline --steps train,triage,evaluate,plots \
    --contexts "2+state" --train-steps 20000 --eval-policies /data/runs/df-c2-state-s0.04-20k/policy.pt
modal run cis6280_modal.py::evaluate --kind goal --policies /data/runs/df-c2-state-s0.04-20k/policy.pt --scenes 100
modal run cis6280_modal.py::triage --agents scripted,teacher,df --policy /data/runs/df-c2-state-s0.04-20k/policy.pt
modal volume get --force cis6280-data runs/plots ./plots     # create ./plots first
```

Without Modal, the same commands work directly with the repo's scripts, for example:

```bash
python -m assignment.training.training.train_policy --cache dataset/derived/jepa-cache-4cube-20k \
    --latents dataset/derived/latents-smwm-c3 --out runs/df-c2-state-s0.04-20k \
    --context 2 --state --max-sigma 0.04 --steps 20000 --eval-every 5000 --save-every 10000
```

Costs on Modal (L4): 20k training steps about 85 min ($1.50); 100-scene policy-only eval about
11 min ($0.35); 100-scene planner eval about 38 min ($1.15).

## Still to do for the submission

- [ ] Official run: `df-c2-state-s0.04-20k`, `--kind goal`, `--scenes 300 --sample-seeds 0 2 3`
      (about 5.7 h on one L4 with 16 workers). Keep the JSON files `evaluate.py` writes.
- [ ] Baseline planner (`policy/df-smwm-c1-sigma04`) on the same GPU and worker count, for the
      3x `agent_s` limit. Our planner config matches the baseline's.
- [ ] Experiment A on the official scenes: the same policy with `--kind df`.
- [ ] Report: method, Experiment B from the table above, failure analysis, AI-use statement
      (Claude was used for planning, code, the Modal scripts and analysis).

## Layout

- `experiments/`: Modal app, `triage.py` (failure labelling from privileged state), `plots.py`,
  `repo_patch/` (the changed files + patch).
- `results/eval/`: `evaluate.py` reports for every row above.
- `results/logs/`: training logs (1 and 2 frames) and the DAgger collection index.
- `results/plots/`: triage, training-curve and eval figures (snapshot before the DAgger-15% and planner runs).
