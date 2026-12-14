# Teammate planner | 100 validation scenes

This development comparison uses the same 100 scenes and sampling seeds 0, 2 and 3 for all five planners. The TA control comes from saved episodes. Each row in results.csv records the peak number of boxes and the agent time in seconds. Timing ratios use the same 300 episodes on RTX A6000 GPUs.

The supplied 32-candidate planner projected 6.06× TA time in a 400-step pilot. The adaptation keeps three gradient steps for four candidates every third decision starting at decision zero and reuses predictions when scoring the combined pool. See peer32_config.json for the supplied settings and gate.json for the pilot. The first cadence projected below 2.85× was selected before scoring the 100 scenes.

| Planner | Mean peak boxes | TA time |
|---|---:|---:|
| Saved TA | 1.343 | 1.00× |
| Demo probes | 1.663 | 1.93× |
| Release-aware gradients | 1.660 | 1.93× |
| Diversity + failure memory | 1.683 | 1.92× |
| Adapted teammate planner | 1.617 | 2.59× |

The adaptation gained 0.273 boxes over TA (paired scene bootstrap 95% interval +0.133 to +0.410). Against diversity + failure memory the change was −0.067 (−0.227 to +0.090). Only 49 of 163 episodes reaching two boxes also reached three. These measurements apply to the adaptation. The original full-frequency method only ran in the timing pilot.

For the archived research environment, run `python -m experiments.nlpgpu.plan3.peer32_study report` from plan3-peer32-repo. To recompute means from this folder without cluster access, run

```sh
python -c "import csv,statistics as s; a=list(csv.DictReader(open('results.csv'))); [print(n,*(s.mean(float(x[k]) for x in a if x['planner']==n) for k in ('max_placed','agent_s'))) for n in sorted({x['planner'] for x in a})]"
```

This folder contains research results and configuration only. The teammate's external source and state probes are required to rerun the planner. The frozen Stage 5 entry remains unchanged.
