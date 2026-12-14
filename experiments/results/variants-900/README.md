# Selected planner on 300 validation scenes

Seeds 0, 2 and 3. The demo-trained top-two planner and TA baseline use saved episodes. Time ratios use only complete matched TA scenes. Conversion rates condition on reaching the lower height.

| Planner | Episodes | Mean peak | 1 → 2 | 2 → 3 | TA time |
|---|---:|---:|---:|---:|---:|
| release_grad | 900 | 1.6989 | 63.2% | 41.7% | 1.927× |
| alpha50_grad_release_c128 | 900 | 1.6911 | 65.1% | 36.1% | 1.927× |
| baseline | 583 | 1.3396 | 42.8% | 24.1% | 1.000× |

Includes 300 reused screening episodes. See outside_screen in report.json for the separate 600-episode comparison on scenes excluded from selection. These are validation results.

The report includes scene-bootstrap 95% intervals for paired differences. The future-value readout uses released demonstrations disjoint from the official scenes.
