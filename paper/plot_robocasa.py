"""Plot measured success and compute from a RoboCasa rollout sweep."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Fresh robocasa_sweep.csv from summarize_runs.py",
    )
    args = parser.parse_args()

    import matplotlib.pyplot as plt

    series = defaultdict(list)
    with args.results.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        parser.error("No measured rollouts found")
    if len({row["split"] for row in rows}) > 1:
        parser.error("Plot one rollout split at a time")
    split = rows[0]["split"]
    scope = (
        "full cohort"
        if all(row["scope"] == "full" for row in rows)
        else "partial or custom run"
    )
    for row in rows:
        if (
            not 0 <= int(row["successes"]) <= int(row["episodes"])
            or int(row["episodes"]) < 1
        ):
            parser.error("Each row must contain valid success and episode counts")
        series[row["method"]].append(row)
    fig, axis = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for method, rows in series.items():
        rows.sort(key=lambda row: int(row["K"]))
        x = [int(row["K"]) for row in rows]
        y = [100 * int(row["successes"]) / int(row["episodes"]) for row in rows]
        compute = [
            float(row["generation_GFLOPs"]) + float(row["selection_GFLOPs"])
            if row["generation_GFLOPs"] and row["selection_GFLOPs"]
            else 0.0
            for row in rows
        ]
        (line,) = axis.plot(x, y, marker="o", label=method)
        axis.scatter(
            x,
            y,
            s=[max(cost / 3, 12) if cost > 0 else 0.0 for cost in compute],
            alpha=0.16,
            color=line.get_color(),
            linewidths=0,
        )
    ticks = [2**exponent for exponent in range(2, 12)]
    axis.set(
        title=f"RoboCasa {split} ({scope})",
        xscale="log",
        xlabel="Generated trajectories per camera",
        ylabel="RoboCasa success rate (%)",
        ylim=(0, 100),
    )
    axis.set_xticks(ticks, labels=[str(k) for k in ticks])
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="upper left", ncols=3, frameon=False, fontsize=8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
