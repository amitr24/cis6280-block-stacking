# CIS 6280 · Four-box stacking

**For grading, use the frozen submission at [commit 34f90ce](https://github.com/amitr24/cis6280-block-stacking/tree/34f90ce059daceb3a4851074bcf5eb11e13607b3).** Our strongest 900-episode result through the Stage 5 evaluator came from **placement-triggered refinement with subgoal lookahead**, evaluated after the submission freeze.

| Planner | Mean peak boxes | TA compute | Run and verify |
|---|---:|---:|---|
| Frozen submission · diversity and failure memory | 1.663 | 1.93× | [Run instructions](#run-the-frozen-submission) · [evaluator JSONs](experiments/official/reports/) |
| Post-freeze · placement with lookahead | **1.684** | **1.87×** | [Run instructions](#run-placement-with-lookahead) · [evaluator JSONs and comparison](experiments/results/placement-planner/lookahead-900/) |

Both results use **900 validation episodes** across 300 scenes and sampler seeds 0, 2, and 3. Compute is mean agent time relative to the TA planner on 579 matched RTX A6000 episodes. Lookahead scored **0.011 boxes higher** than placement alone (paired 95% interval −0.064 to +0.089). [Full paired comparison](experiments/results/placement-planner/lookahead-900/comparison.json)

## Set up an evaluation checkout

Use Linux with NVIDIA CUDA and EGL. From a full checkout of this repository, create a fresh worktree at the frozen commit for the planner you want to run. Change the worktree path to `../cis6280-lookahead` for the lookahead run.

~~~bash
export SOURCE_CHECKOUT="$PWD"
worktree=../cis6280-frozen
git worktree add --detach "$worktree" 34f90ce059daceb3a4851074bcf5eb11e13607b3
cd "$worktree"

PYTHON_BIN=python3.13 bash scripts/setup.sh
source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID
~~~

The setup script installs the dependencies and pinned hand assets. Put the released TA policy, world model, and validation goals at **`p/policy.pt`**, **`w/model.pt`**, and **`g/goals.npz`**, respectively. The probes are already checked in. The [artifact download and hash checks](experiments/results/placement-planner/#set-up-a-separate-evaluation-checkout) give the exact commands and verify all five inputs. Use the short paths above to keep evaluator filenames within filesystem limits.

The commands below default to one GPU and one worker. To use several GPUs on one host, export the IDs assigned to your job and use one worker per ID, for example `export GPUS=0,1 WORKERS=2`. The evaluator uses those IDs for both CUDA and EGL. The archived runs used RTX A6000 GPUs, Python 3.13.16, PyTorch 2.14.0+cu130, NumPy 2.5.3, and MuJoCo 3.13.0.

## Run the frozen submission

For **validation**, run this from the unpatched worktree. The Stage 5 launcher verifies the input hashes and writes one evaluator JSON per sampler seed.

~~~bash
export POLICY=p/policy.pt WORLD_MODEL=w/model.pt GOALS=g/goals.npz
export OUT=validation-frozen
bash experiments/official/stage5.sh
~~~

For **course grading**, run the course-provided held-out evaluator command and goals from the same unpatched worktree. Pass `--configs "$(cat experiments/official/config.json)"` and set `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Keep held-out outputs separate from validation. [Frozen planner configuration and evaluation notes](experiments/official/README.md)

## Run placement with lookahead

From a separate fresh worktree at the frozen commit, complete the common setup and apply the archived evaluator wiring. The run below uses **128 candidates and refinement width two**, the setting evaluated on all 900 episodes.

~~~bash
archive="$SOURCE_CHECKOUT/experiments/results/placement-planner/lookahead-900"
git apply --check "$archive/evaluator.patch"
git apply "$archive/evaluator.patch"
cp "$archive"/{fixed_budget,placement_budget,subgoal_lookahead}.py experiments/official/

export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1
export PLACEMENT_OUT="$PWD/validation-lookahead"
mkdir -p "$PLACEMENT_OUT"
cfg=$(python -c 'import json; c=json.load(open("experiments/official/config.json")); c.update(reserve=16,ahead=True); print(json.dumps(c))')

python -m assignment.training.planning.evaluate p/policy.pt \
  --world-model w/model.pt --kind goal --goals g/goals.npz \
  --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
  --configs "$cfg" --gpus "${GPUS:-0}" --workers "${WORKERS:-1}" \
  --out-dir "$PLACEMENT_OUT"
~~~

See the [original Slurm launcher](experiments/results/placement-planner/lookahead-900/lookahead900.sbatch) for the distributed scene partition and the [results verification procedure](experiments/results/placement-planner/#check-the-reported-numbers) to check the episode keys and recompute the means. The frozen planner's timing guard can affect action selection across machines. The post-freeze placement schedule uses fixed attempt counts and predicted placement outcomes.

## Planner and experiments

- **Rank proposals with the frozen world model.** The released diffusion policy samples action sequences. The planner averages terminal and closest-approach squared latent distances to the active visual subgoal, then executes one action block and replans.
- **Refine distinct proposals and avoid repeating stalls.** One bounded gradient step updates the best proposal and a diverse proposal selected from the top 16. The original proposals stay in the pool. The planner scores grasp and release transitions with two frozen probes and penalizes repeated actions when an empty-hand approach stalls.
- **Focus refinement on placement and look ahead.** The post-freeze variant schedules 47 fixed attempts and reserves up to 16 for carry decisions where predicted placement outcomes disagree. When the observation is near the active subgoal, a rollout earns a bounded bonus for predicting that it will reach that subgoal and then move toward the next one. [Placement method](experiments/results/placement-planner/METHODS.tex) · [Lookahead implementation](experiments/results/placement-planner/lookahead-900/subgoal_lookahead.py)

The released policy, world model, and goal images stay frozen. At evaluation, the planner uses camera observations, goal images, predicted latents, and action history. The probes were fit offline with simulator-derived labels from released demonstrations, using scenes outside the 300-scene validation set. [Probe provenance](experiments/results/benchmark-900/README.md)

| Evidence | What it measures |
|---|---|
| [Experiment A · matched ablations](experiments/results/placement-planner/experiment-a/comparison_with_lookahead.json) | Staged deterministic components, including placement with and without lookahead, on the same 96 episodes |
| **Experiment B** · [placement curve](experiments/results/placement-planner/experiment-b/score_vs_compute.png) · [lookahead curve](experiments/results/placement-planner/experiment-b/lookahead-curve/score_vs_compute.png) · [lookahead data](experiments/results/placement-planner/experiment-b/lookahead-curve/comparison.json) | Score versus compute on the same 96 validation episodes. Lookahead at 192 / 2 scored 1.760 mean peak boxes at 2.24× Baseline Planner compute. |
| [Full validation and pilot archive](experiments/results/placement-planner/) | Episode reports, exact configurations, and reproduction scripts |

On both Experiment B graphs, **192 / 2** means the planner generates **192 candidate action sequences per decision** and refines **up to 2 trajectories per gradient update**. The horizontal axis measures agent time relative to the Baseline Planner.

## Course repository

World Model Gym provides the Sharpa Wave hand simulator and the four-box task with two wrist cameras. [Course overview](assignment/README.md) · [Planning track](assignment/planning/README.md) · [Training track](assignment/training/README.md) · [Simulator guide](docs/SIMULATOR.md) · [Box-stacking task](docs/SHARPA_BOX_STACKING.md)
