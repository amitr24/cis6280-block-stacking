# Seven planner variants on 100 scenes

Seeds 0, 2 and 3. The demo-trained top-two planner and TA baseline use saved episodes. Time ratios use only complete matched TA scenes. Conversion rates condition on reaching the lower height.

| Planner | Episodes | Mean peak | 1 → 2 | 2 → 3 | TA time |
|---|---:|---:|---:|---:|---:|
| alpha50_grad_release_c128 | 300 | 1.6633 | 66.7% | 33.7% | 1.929× |
| release_grad | 300 | 1.6600 | 64.8% | 39.6% | 1.927× |
| future_value | 300 | 1.6567 | 63.8% | 41.4% | 1.926× |
| carry_consistency | 300 | 1.6533 | 65.7% | 35.9% | 1.930× |
| placement_grad | 300 | 1.6500 | 62.6% | 39.1% | 1.927× |
| allocate | 300 | 1.6433 | 60.5% | 34.8% | 1.878× |
| robust | 300 | 1.5400 | 55.0% | 35.2% | 2.248× |
| phase | 300 | 1.5000 | 56.8% | 33.1% | 1.928× |
| baseline | 300 | 1.3433 | 37.0% | 28.0% | 1.000× |

Highest mean among new variants below 3×, breaking ties by lower time and then name — release_grad. Selection on these scenes can inflate the apparent gain.

The report includes scene-bootstrap 95% intervals for paired differences. The future-value readout uses released demonstrations disjoint from the official scenes.
