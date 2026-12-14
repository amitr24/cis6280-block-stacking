# Official validation reports

[Code freeze](https://github.com/amitr24/cis6280-block-stacking/tree/34f90ce059daceb3a4851074bcf5eb11e13607b3/experiments/official) · [Reproduction commands](../README.md)

Mean peak **1.663333** over all 900 validation episodes. Mean agent time **100.242 seconds**. Timing ratio **1.9282×** on 579 matched episodes from the saved TA reference (193 complete three-seed scenes, RTX A6000). This comparison uses the [trio900 baseline rows](../../results/planner-followup/episodes.csv). The December 15 held-out evaluation determines grading.

The three JSON files are byte-for-byte evaluator outputs, renamed by sample seed for shorter paths. Verify with `sha256sum -c SHA256SUMS`. This results-only commit follows the frozen code commit recorded in each file.

For a fresh checkout, run `python scripts/fetch_assets.py` from the repository root in the course environment to install the pinned Sharpa hand assets before following the validation commands. The official run used eight RTX A6000 GPUs, one worker per GPU, and `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
