# CIS 6280 · Frozen planning submission

The entry point is [Stage 5 evaluate.py](../../assignment/training/planning/evaluate.py). Only the agent factory changes there. A goal config with `experiment=diverse_memory` loads [TrioAgent](trio.py) with the [exact configuration](config.json). The ordinary TA planner and policy remain available. The weights and Python modules in this directory come from the completed diversity + memory experiment.

## Reproduce validation

Use Linux with NVIDIA CUDA and EGL. The evaluation environment used Python 3.13.16, PyTorch 2.14.0+cu130, NumPy 2.5.3 and MuJoCo 3.13.0. See the [course setup](../../assignment/training/README.md). Run from the repository root. Use the released [policy and world model](https://huggingface.co/YongYong/cis6280-stack-world-models-v2) and [validation goals](https://huggingface.co/datasets/YongYong/cis6280-stack-datasets-v2). The launcher checks all three hashes and both fitted probes. Keep directory names short because the evaluator embeds them in report filenames.

```bash
export POLICY=p/policy.pt WORLD_MODEL=w/model.pt GOALS=g/goals.npz
export GPUS=0 WORKERS=1 OUT=official-validation
bash experiments/official/stage5.sh
```

On an eight-GPU host use `GPUS=0,1,2,3,4,5,6,7 WORKERS=8` with GPUs assigned to the job and matching CUDA/EGL indices. One worker per GPU avoids competing inference workloads. The launcher invokes the original CLI with 300 scenes, target 4, horizon 1795 and sample seeds 0, 2, 3. It writes a separate report per seed. Average the 900 episode values of `max_placed` and separately average `agent_s`. Compute ratios must use the TA planner on matching hardware. The planner's timing guard can affect action selection across machines.

## December 15 held-out evaluation

Use the frozen code commit and the course's forthcoming held-out command and goals. Supply the same JSON config via `--configs "$(cat experiments/official/config.json)"` to the goal planner. Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting Python. Run the evaluator directly for held-out data. The validation launcher intentionally checks the validation goal hash and is specific to that dataset. Do not substitute the repository's test split. Keep the three original held-out reports separate from validation.

## What the planner uses

At every decision, score 128 frozen policy proposals over 16 predicted blocks by equal parts terminal and minimum squared distance to the active supplied subgoal. Every fourth decision, if mean planning latency allows, refine the best sequence and a second, distinct sequence among the top 16. The second maximizes squared difference over four standardized action blocks weighted by a descending rank weight from 1 to 0.25. One action-only gradient step updates the first four blocks at step size 0.025. The initial candidates remain eligible. A camera-based release check affects final ranking. When an empty-hand approach stalls, a temporary penalty discourages repeating the preceding eight executed blocks. Execute one block and replan. See [algorithm and comparisons](../results/planner-followup/README.md).

The supplied world model, policy and goals stay frozen. The planner reads camera frames, supplied goals, predicted latents and its own action history. No simulator state, scene reconstruction or scripted controller is used for action selection. Offline, the two linear probes use simulator-derived labels from the released demonstration shard `bc-noise-4cube-20k/episodes-00000-of-00040.tar` at dataset revision `3709e87e9e00838b96e7854c8db463025fd38b7a`. The 120 fitting and 32 calibration scenes exclude all 300 validation scenes. See [probe provenance](../results/benchmark-900/README.md). Validation results informed hyperparameter selection. Only the course-held-out evaluation determines performance points and ranking.

