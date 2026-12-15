"""Plot the placement score--compute results from placement-ab's comparison.json."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    rows = report["results"]
    figure, axis = plt.subplots(figsize=(7.6, 5), layout="constrained")
    for counts, widths, label, marker in (
        ([16, 32, 64, 128, 192], [2] * 5, "Vary candidates, refine 2", "o"),
        ([128] * 3, [2, 4, 8], "Generate 128, vary gradient width", "s"),
    ):
        points = [rows[f"placement_{n}_top{k}"] for n, k in zip(counts, widths)]
        axis.plot([p["ta_ratio"] for p in points], [p["mean"] for p in points],
                  marker=marker, label=label)
        for n, k, point in zip(counts, widths, points):
            if n == 128 and k == 2 and marker == "s":
                continue
            axis.annotate(f"{n} / {k}", (point["ta_ratio"], point["mean"]),
                          xytext=(4, 5 if marker == "o" else -11),
                          textcoords="offset points", fontsize=8)
    if "placement_lookahead" in rows:
        point = rows["placement_lookahead"]
        axis.scatter(point["ta_ratio"], point["mean"], marker="D", s=88, facecolors="none",
                     edgecolors="tab:green", linewidths=1.5,
                     label="Lookahead at 128 / 2", zorder=4)
    axis.axvline(3, color="0.45", linestyle="--", label="3× compute cap")
    axis.set(xlabel="Agent time relative to Baseline Planner",
             ylabel="Mean peak boxes (96 episodes)")
    figure.suptitle("Placement-triggered refinement", fontsize=14)
    axis.set_title("Point labels show candidates generated per decision /\n"
                   "maximum trajectories refined per gradient update", fontsize=10, pad=9)
    axis.grid(alpha=.2)
    axis.legend(loc="lower right", bbox_to_anchor=(.94, .02), fontsize=9)
    figure.savefig(args.output, dpi=200)


if __name__ == "__main__":
    main()
