# CIS 6280 Planning · Four-box stacking

The strongest configuration evaluated on all 900 validation episodes is **placement-triggered refinement with subgoal lookahead**. It scores **1.684 mean peak boxes at 1.87× TA compute**. The **frozen grading submission** is commit [34f90ce](https://github.com/amitr24/cis6280-block-stacking/tree/34f90ce059daceb3a4851074bcf5eb11e13607b3), which scored **1.663 at 1.93× TA compute** on the same episodes. The lookahead planner was evaluated after the freeze.

| What to run | Planner | Reproduction |
|---|---|---|
| Frozen submission for grading | Diversity and failure memory at `34f90ce` | [Frozen setup and validation](#reproduce-the-frozen-validation-run) · [original evaluator reports](experiments/official/reports/) |
| Best full-validation configuration | Placement-triggered refinement with subgoal lookahead | [Full lookahead commands](#reproduce-the-best-full-validation-run) · [900-episode reports](experiments/results/placement-planner/lookahead-900/) |

## Setup for either validation run

Run these commands from the root of the GitHub checkout on Linux with NVIDIA CUDA and EGL. Choose one worktree per run so the frozen code and the lookahead patch stay separate.

~~~bash
export SOURCE_CHECKOUT="$PWD"
export FROZEN_COMMIT=34f90ce059daceb3a4851074bcf5eb11e13607b3

worktree=../cis6280-frozen  # Use ../cis6280-lookahead for the lookahead run.
git worktree add --detach "$worktree" "$FROZEN_COMMIT"
cd "$worktree"

bash scripts/setup.sh
source .venv/bin/activate

hf download YongYong/cis6280-stack-world-models-v2 \
  policy/df-smwm-c1-sigma04/policy.pt jepa/smwm-c3/model.pt \
  --local-dir checkpoints
hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset \
  goals/scripted-val300-every80/goals.npz --local-dir dataset

mkdir -p p w g
cp checkpoints/policy/df-smwm-c1-sigma04/policy.pt p/policy.pt
cp checkpoints/jepa/smwm-c3/model.pt w/model.pt
cp dataset/goals/scripted-val300-every80/goals.npz g/goals.npz

sha256sum -c <<'SHA256'
8e1e0cea81ab55d0b2223ea28fa70c429227522f2543b98c43f3ae05048788f3  p/policy.pt
26590118c9cb38e6af88248a3379c6622c89160d605d68e7d48f586527e821aa  w/model.pt
806baf20fe85e4e48a071e97625624ac704a4cb5c1b1a2a98f6384ab134fa965  g/goals.npz
c525cca4afd89180269bf410936067a36f8dcc6bc09ae0f6dfd3506cd91dc321  experiments/official/linear_probe.pt
fad442f3871bf12a922b4514c8f1bf323f94ed5994418e8381a6559a40d2b910  experiments/official/release_probe.pt
SHA256
~~~

The setup script installs the course dependencies and downloads the pinned hand meshes. The validation run used Python 3.13.16, PyTorch 2.14.0+cu130, NumPy 2.5.3, and MuJoCo 3.13.0. Keep the short artifact paths above because the evaluator includes path components in its report filenames. For multiple GPUs on one host, set `GPUS` to the assigned GPU IDs and `WORKERS` to the number of IDs, for example `GPUS=0,1 WORKERS=2`. Use matching CUDA and EGL GPU assignments.

## Reproduce the frozen validation run

In the unpatched frozen worktree, run the Stage 5 launcher. It evaluates 300 validation scenes with sampler seeds 0, 2, and 3 and writes a report for each seed.

~~~bash
export POLICY=p/policy.pt WORLD_MODEL=w/model.pt GOALS=g/goals.npz
export GPUS=0 WORKERS=1 OUT=validation-frozen
bash experiments/official/stage5.sh
~~~

For the **course held-out evaluation**, use the frozen worktree and the course-provided evaluator command and goals. Pass the frozen config with `--configs "$(cat experiments/official/config.json)"` and set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting Python. The Stage 5 validation launcher checks the validation goals hash and is intended for the validation data. Keep held-out evaluator JSONs separate. [Frozen config and planner details](experiments/official/README.md)

## Reproduce the best full-validation run

From a separate worktree at the same frozen commit, after the common setup, apply the archived evaluator patch and copy the exact planner modules. The variant is selected by `reserve=16` and `ahead=true`. It uses **128 candidates and refines two at a time**, the configuration evaluated on all 900 episodes.

~~~bash
archive="$SOURCE_CHECKOUT/experiments/results/placement-planner/lookahead-900"
git apply --check "$archive/evaluator.patch"
git apply "$archive/evaluator.patch"
cp "$archive"/{fixed_budget,placement_budget,subgoal_lookahead}.py experiments/official/

export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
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

The archived [distributed launcher](experiments/results/placement-planner/lookahead-900/lookahead900.sbatch) shows how the original run divided scenes across A6000s. Each scene-and-seed pair must appear once. The [reproduction guide](experiments/results/placement-planner/#check-the-reported-numbers) includes a script to verify the 900 keys and recompute mean peak boxes and mean agent seconds. The reported compute ratios use the same 579 episodes with saved TA timings on RTX A6000s.

## What we changed

- **Score action sequences with the frozen world model.** We sample candidates from the released TA diffusion policy and rank their 16-block predictions by equal weights on terminal and minimum squared latent distance to the active visual subgoal. The agent executes one block and replans from the next observation.
- **Refine distinct candidates and recover from stalled approaches.** The planner applies one bounded action-gradient step to the best candidate and a diverse candidate from the top 16, retaining the originals for final ranking. Frozen linear probes estimate grasp, stack progress, and release readiness. A short failure memory discourages repeating actions during a stalled empty-hand approach.
- **Schedule refinement around placement and score the next subgoal.** The deterministic placement variant schedules 47 refinement attempts and reserves up to 16 for carry decisions with conflicting predicted placement outcomes. Lookahead adds a bounded bonus when a rollout predicts reaching the active subgoal before making progress toward the next supplied image. It uses the existing rollouts and preserves the subgoal-advancement rule.

The policy, world model, and supplied goals stay frozen. The planner uses camera observations, supplied images, predictions, and action history. The probes were fit offline on simulator-derived labels from released demonstrations that exclude the 300 validation scenes. [Report-ready methods](experiments/results/placement-planner/METHODS.tex) · [Probe provenance](experiments/results/benchmark-900/README.md)

### Experiments and evidence

- **Experiment A** uses the same 96 episodes for the staged deterministic ablations, including placement with and without lookahead. [Full paired ablation](experiments/results/placement-planner/experiment-a/comparison_with_lookahead.json)
- **Experiment B** sweeps candidate counts and refinement widths on those same 96 episodes. The strongest 96-episode lookahead setting had 192 candidates and width 2, scoring 1.760 at 2.24× compute. The 900-episode result reported above uses 128 candidates and width 2. [Lookahead curve](experiments/results/placement-planner/experiment-b/lookahead-curve/score_vs_compute.png) · [curve data and compute caps](experiments/results/placement-planner/experiment-b/lookahead-curve/comparison.json)
- **Full matched validation** shows a lookahead gain of +0.011 boxes over placement alone, with a paired 95% interval of −0.064 to +0.089. [900-episode comparison](experiments/results/placement-planner/lookahead-900/comparison.json)

## Course repository and simulator

This is the World Model Gym assignment repository. The task uses a five-finger Sharpa Wave hand and two wrist cameras to stack four boxes in a goal zone. The [course assignment](assignment/README.md) links the [Planning Track](assignment/planning/README.md) and [Training Track](assignment/training/README.md). The [simulator guide](docs/SIMULATOR.md) documents installation, rendering, and interactive playback. See the [task specification](docs/SHARPA_BOX_STACKING.md) and [varied boxes specification](docs/SHARPA_VARIED_BOXES.md) for scene generation, controls, and scoring.
