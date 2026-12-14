# Diversity alone across 300 validation scenes

Development run with 128 candidates, two gradient refinement candidates and the demo-trained probes. Diversity changes the choice of refinement candidates. The comparison planner also penalizes repeating unsuccessful actions. Both used the frozen TA policy, world model and goals, with seeds 0, 2 and 3. These are research harness measurements. Use the separate Stage 5 evaluator outputs for official results.

| Planner | Mean peak boxes (900 episodes) | Time relative to TA (579 paired episodes) |
|---|---:|---:|
| Demo probes | 1.691 | 1.927× |
| Release-aware gradient | 1.699 | 1.927× |
| Diversity + failure memory | 1.708 | 1.926× |
| Diversity alone | 1.639 | 1.927× |

Diversity alone trailed the combination by 0.069 boxes (paired scene bootstrap 95% interval −0.139 to +0.003). On the 200 validation scenes outside the 100-scene component screen the difference was −0.098 (−0.187 to −0.013). This subset was used in other development runs. Selection and repeated comparisons limit inference.

The largest difference in threshold counts occurred at three boxes. Diversity alone reached three in 165 of 490 episodes that reached two (33.7%). With memory that was 205 of 503 (40.8%). The two groups reaching two can differ in difficulty. These counts do not establish why the planner failed.

The saved TA records cover 583 episodes, including 193 complete scenes. Only those 579 matched episodes enter TA comparisons on RTX A6000 GPUs. The diversity-only gain over TA was +0.326 (95% interval +0.221 to +0.432). No new TA episodes were run.

From this directory, recompute full means and conditional progression from results.csv with

```sh
python - <<'PY'
import csv, statistics
a = list(csv.DictReader(open('results.csv')))
for name in sorted({x['planner'] for x in a}):
    peaks = [int(x['max_placed']) for x in a if x['planner']==name]
    print(name, len(peaks), statistics.mean(peaks),
          sum(p>=3 for p in peaks)/sum(p>=2 for p in peaks))
PY
```

The archived report.json contains all paired comparisons, diagnostics and the research manifest ID. The winner field identifies the arm promoted from screening. The frozen submission remains [diversity with memory](../../official/README.md).
