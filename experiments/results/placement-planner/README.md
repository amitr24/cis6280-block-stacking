# Placement planner and subgoal lookahead

These are post-freeze CIS 6280 planning experiments. The course submission is the [frozen planner at commit 34f90ce](https://github.com/amitr24/cis6280-block-stacking/tree/34f90ce059daceb3a4851074bcf5eb11e13607b3), with its own [official validation reports](../../official/reports/). See [Methods](METHODS.tex) for report-ready text about the deterministic placement planner.

## Results at a glance

Full validation uses the same 300 scenes and sampler seeds 0, 2, and 3 (900 episodes). Time ratios use the saved TA baseline on 579 matched episodes from 193 complete three-seed scenes, on RTX A6000s.

| Full validation planner | Mean peak boxes | TA compute | Original evaluator reports and comparison |
|---|---:|---:|---|
| Frozen submission | 1.663 | 1.93× | [Official reports](../../official/reports/) |
| Evenly spaced refinement | 1.617 | 1.94× | [Evenly spaced](evenly-spaced-900/) |
| Placement-triggered refinement | 1.673 | 1.86× | [Placement](placement-900/) |
| Placement with third-box candidate expansion | 1.659 | 1.88× | [Candidate expansion](third-box-900/) |
| Placement with subgoal lookahead | **1.684** | **1.87×** | [Lookahead](lookahead-900/) |

Lookahead is +0.011 boxes versus placement alone on the matched 900 episodes, with a paired 95% scene-bootstrap interval of −0.064 to +0.089. The released policy, world model and goals were frozen throughout. All scores report the peak box count during the episode.

## Experiments A and B

Both experiments use the same **32 validation scenes × seeds 0, 2, and 3**. The scene IDs appear in each comparison JSON. Performance uses all 96 episodes per setting. Compute ratios use 42 episodes with saved matched TA timings. The base arm's fresh timing differs from the saved timing reference, which is why its ratio is 0.82×.

| Experiment | Data and artifacts |
|---|---|
| **A · Deterministic planner ablations** | [Extended table with lookahead](experiment-a/comparison_with_lookahead.json) · [original comparison](experiment-a/comparison.json) · [evaluator reports and source](experiment-a/) |
| **B · Placement compute sweep** | [Score-versus-compute figure](experiment-b/score_vs_compute.png) · [data with one lookahead point](experiment-b/comparison_with_lookahead.json) · [evaluator reports and source](experiment-b/) |
| **B · Lookahead compute sweep** | [Score-versus-compute figure](experiment-b/lookahead-curve/score_vs_compute.png) · [matched data and cap flags](experiment-b/lookahead-curve/comparison.json) · [evaluator reports and source](experiment-b/lookahead-curve/) |

A adds Alpha50, action clipping, candidate scaling, probe scoring, gradients, diversity, memory, placement-triggered scheduling, and lookahead in controlled stages. The diversity and memory rows also test the two components separately. The 47-attempt fixed control isolates the placement trigger. The 63-attempt fixed control matches its maximum budget.

B varies candidate count at width two (16, 32, 64, 128 and 192) and width at 128 candidates (2, 4 and 8). The two sweeps share the 128-candidate, width-two setting. Treat the 96-episode comparisons as development results. The 900-episode rows above are separate.

### Lookahead configuration results

| Candidates | Refinement width | Mean peak boxes | TA compute | At or under 3× |
|---:|---:|---:|---:|:---|
| 16 | 2 | 1.698 | 1.27× | Yes |
| 32 | 2 | 1.594 | 1.27× | Yes |
| 64 | 2 | 1.542 | 1.39× | Yes |
| 128 | 2 | 1.646 | 1.82× | Yes |
| 192 | 2 | 1.760 | 2.24× | Yes |
| 128 | 4 | 1.510 | 1.83× | Yes |
| 128 | 8 | 1.573 | 1.80× | Yes |

All means use 96 episodes. Timing ratios use 42 matched TA episodes.
The 128-candidate, width-two point reuses the exact lookahead pilot. The other six arms were evaluated afresh.

### Other matched pilots

| Pilot | Peak boxes | Matched reference | Results |
|---|---:|---:|---|
| Placement-triggered | 1.792 | 1.521 evenly spaced | [96 episodes](placement-pilot/) |
| Proposal acceptance | 1.542 | 1.521 evenly spaced | [96 episodes](acceptance-pilot/) |
| Placement plus proposal acceptance | 1.708 | 1.792 placement | [96 episodes](combined-pilot/) |
| Third-box expansion | 1.583 | 1.604 placement | [96 episodes](third-box-pilot/) |
| Subgoal lookahead | 1.646 | 1.604 placement | [96 episodes](lookahead-pilot/) |

The last two pilots share A/B's 32 scenes. The first three use a different slice. Compare each arm within its own episode set. In the third-box pilot's archived JSON, the field named `acceptance` refers to the candidate-expansion arm.

## Reproduce validation

### Set up a separate evaluation checkout

Use Linux with NVIDIA CUDA and EGL. The A6000 runs used one evaluation worker per GPU. The [course setup](../../../assignment/training/README.md) and [frozen Stage 5 instructions](../../official/README.md#reproduce-validation) list the environment, model artifacts, and expected input hashes. The only required model files are the TA policy, TA world model, frozen validation goals, and the two checked-in probe weights.

From the root of a checkout containing these result files, create a separate evaluation worktree at the frozen commit. Use a new path if the example worktree already exists.

~~~bash
results="$PWD/experiments/results/placement-planner"
git worktree add --detach ../cis6280-repro 34f90ce059daceb3a4851074bcf5eb11e13607b3
cd ../cis6280-repro
bash scripts/setup.sh
source .venv/bin/activate

hf download YongYong/cis6280-stack-world-models-v2 \
  policy/df-smwm-c1-sigma04/policy.pt jepa/smwm-c3/model.pt --local-dir checkpoints
hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset \
  goals/scripted-val300-every80/goals.npz --local-dir dataset

mkdir -p p w g
cp checkpoints/policy/df-smwm-c1-sigma04/policy.pt p/policy.pt
cp checkpoints/jepa/smwm-c3/model.pt w/model.pt
cp dataset/goals/scripted-val300-every80/goals.npz g/goals.npz
grep -E '[a-f0-9]{64}' experiments/official/stage5.sh
sha256sum p/policy.pt w/model.pt g/goals.npz \
  experiments/official/linear_probe.pt experiments/official/release_probe.pt
~~~

Compare the hashes with the ones printed from the validation launcher. The short artifact paths keep the evaluator's filenames within filesystem limits.

### Run placement or lookahead on all 900 episodes

Choose one variant per clean evaluation worktree. Both use the same policy, model, goals, scene sampler, and evaluator metric. The archived patches only wire the alternative planner classes into the evaluator.

~~~bash
variant=lookahead  # or: placement
if [ "$variant" = lookahead ]; then
  git apply "$results/lookahead-900/evaluator.patch"
  cp "$results"/lookahead-900/{fixed_budget,placement_budget,subgoal_lookahead}.py experiments/official/
else
  git apply "$results/launch/placement.patch"
  cp "$results"/source/placement32-repo/{fixed_budget,placement_budget}.py experiments/official/
fi

export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1
export PLACEMENT_OUT="$PWD/val-$variant"
mkdir -p "$PLACEMENT_OUT"
cfg=$(python -c 'import json,sys; c=json.load(open("experiments/official/config.json")); c["reserve"]=16; c.update(ahead=True) if sys.argv[1]=="lookahead" else None; print(json.dumps(c))' "$variant")

python -m assignment.training.planning.evaluate p/policy.pt \
  --world-model w/model.pt --kind goal --goals g/goals.npz \
  --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
  --configs "$cfg" --gpus 0 --workers 1 --out-dir "$PLACEMENT_OUT"
~~~

To parallelize on a node, pass the assigned CUDA/EGL GPU IDs to `--gpus` and set `--workers` to the number of IDs. The [placement launcher](launch/placement900-all-fresh.sbatch) and [lookahead launcher](lookahead-900/lookahead900.sbatch) record the distributed partitions used on the original cluster. If splitting jobs, verify that their combined JSON files contain each scene-and-seed pair exactly once.

### Reproduce the 96-episode score–compute sweep

The sweep uses the 32 consecutive validation scenes starting at scene seed **100670**. Use `--start-seed 100670 --scenes 32 --sample-seeds 0 2 3` in the evaluator command above. To reproduce the complete lookahead sweep, use a clean evaluation worktree with the [sweep's evaluator patch and source snapshots](experiment-b/lookahead-curve/) instead of the full-lookahead patch. Copy the archived modules into `experiments/official/`, then apply the configuration matrix defined in the archived sweep launcher. All arms set `reserve=16` and `ahead=true`. The width-two arm uses the default width, so omit the `width` key for that arm. The 128/2 point reuses the matching [lookahead pilot](lookahead-pilot/).

The [Experiment A launcher and source](experiment-a/) provide the deterministic component ablations. The [placement compute launcher and source](experiment-b/) provide the same sweep without the lookahead bonus. Their cluster-specific paths can be replaced with the artifact and output paths above. The archived results scripts show the exact pairing and aggregation.

### Check the reported numbers

The archived episode files retain the original evaluator JSON content with shortened filenames. The placement planner uses no elapsed-time condition to select actions. Time is measured to check compute eligibility. Wall-clock measurements can vary across hardware and loads, so compare TA and planner timings from the same GPU model and matched episode keys.

~~~bash
python - "$PLACEMENT_OUT" <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean

episodes = {}
for path in Path(sys.argv[1]).glob("p.*.json"):
    report = json.loads(path.read_text())
    for episode in report["episodes"]:
        key = (episode["scene_seed"], report["sample_seed"])
        assert key not in episodes, key
        episodes[key] = episode
assert len(episodes) == 900
assert {seed for _, seed in episodes} == {0, 2, 3}
scene_sets = [{scene for scene, seed in episodes if seed == p} for p in (0, 2, 3)]
assert len(scene_sets[0]) == 300 and scene_sets[0] == scene_sets[1] == scene_sets[2]
print("mean peak boxes", mean(row["max_placed"] for row in episodes.values()))
print("mean agent seconds", mean(row["agent_s"] for row in episodes.values()))
PY
~~~

For compute ratios and intervals, use the matched episode sets and scene-level bootstrap in the archived comparison scripts. The TA timing references are the `baseline` rows from `trio900` in the [archived episode table](../planner-followup/episodes.csv). For grading, use the frozen checkout and the course's held-out command and inputs. Keep those outputs separate from validation.
