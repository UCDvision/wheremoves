"""Summarize trajectory metrics and per-episode RoboCasa outcomes."""

import argparse
from pathlib import Path
import csv
import json
import math
from collections import defaultdict
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wheremoves import stereo4d
from wheremoves.robocasa.rollout import write_summary
from wheremoves.robocasa.prepare import COHORTS, cohort
from wheremoves.data import IN_DISTRIBUTION, ZERO_SHOT, PAPER_K as KS

METRICS = ("ADE", "FDE", "PWT_percent")


def write(directory, name, rows):
    with (directory / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def display_row(row):
    return dict(
        dataset=row["dataset"],
        method=row["method"],
        assignment=row["assignment"],
        error_unit=row["error_unit"],
        **{metric: f"{float(row[metric]):.2f}" for metric in METRICS},
    )


def table_with_gap(rows):
    buckets = defaultdict(list)
    for row in rows:
        if row["method"] != "Oracle" or row["assignment"] == "C":
            buckets[row["dataset"], row["assignment"]].append(row)
    output = []
    for (dataset, assignment), bucket in sorted(buckets.items()):
        by_method = {row["method"]: row for row in bucket}
        oracle = next(
            row
            for row in rows
            if row["dataset"] == dataset
            and row["assignment"] == "C"
            and row["method"] == "Oracle"
        )
        ours = by_method["Ours"]
        baseline = [by_method[name] for name in ("Random", "Grid", "DINOv2", "DINOv3")]
        output.extend(display_row(row) for row in bucket)
        gap = {}
        for metric in METRICS:
            best = max if metric == "PWT_percent" else min
            base = best(float(row[metric]) for row in baseline)
            denominator = float(oracle[metric]) - base
            gap[metric] = (
                f"{100 * (float(ours[metric]) - base) / denominator:.1f}%"
                if denominator
                else ""
            )
        output.append(
            dict(
                dataset=dataset,
                method="Gap closed",
                assignment=assignment,
                error_unit="percent",
                **gap,
            )
        )
    return output


def equal_k_mean(records):
    series = defaultdict(list)
    for row in records:
        series[
            row["dataset"], row["method"], row["assignment"], row["error_unit"]
        ].append(row)
    rows = []
    for (dataset, method, assignment, unit), values in sorted(series.items()):
        if sorted(map(int, (row["K"] for row in values))) != list(KS):
            raise ValueError(
                f"Incorrect K coverage for {dataset}/{method}/{assignment}"
            )
        rows.append(
            dict(
                dataset=dataset,
                method=method,
                assignment=assignment,
                error_unit=unit,
                **{
                    metric: mean(float(row[metric]) for row in values)
                    for metric in METRICS
                },
            )
        )
    return rows


NAMES = {
    "ours": "Ours",
    "random": "Random",
    "grid": "Grid",
    "dinov2": "DINOv2",
    "dinov3": "DINOv3",
    "oracle": "Oracle",
}


def trajectories(root, split):
    datasets, ks = (
        (IN_DISTRIBUTION, KS) if split == "in_distribution" else (ZERO_SHOT, (8,))
    )
    expected = {
        (dataset, k, method, assignment)
        for dataset in datasets
        for k in ks
        for method in NAMES
        for assignment in ("C", "C+NN")
        if method != "oracle" or assignment == "C"
    }
    seen = set()
    selector = None
    records = []
    for source in sorted(root.glob("*.csv")):
        with source.open(newline="", encoding="utf-8") as stream:
            for line in csv.DictReader(stream):
                if line.get("split") != split or line.get("scope") != "full":
                    raise ValueError(
                        f"{source}: run the full {split} evaluation before formatting tables"
                    )
                if (
                    line["dataset"] == "stereo4d"
                    and line.get("track_source") != stereo4d.PROTOCOL
                ):
                    raise ValueError(
                        f"{source}: rerun Stereo4D with the Table 3 MolmoMotion subset"
                    )
                if line["method"] == "ours":
                    fingerprint = line["selector_sha256"]
                    if not fingerprint or selector not in (None, fingerprint):
                        raise ValueError(
                            f"{source}: missing or inconsistent selector checkpoint"
                        )
                    selector = fingerprint
                if line["method"] == "oracle" and line["assignment"] == "C+NN":
                    continue
                key = (
                    line["dataset"],
                    int(line["K"]),
                    line["method"],
                    line["assignment"],
                )
                if key in seen or key not in expected:
                    raise ValueError(f"{source}: duplicate or unexpected row {key}")
                if any(
                    int(line[f"{metric}_windows"]) <= 0
                    or not math.isfinite(float(line[metric]))
                    for metric in ("ADE", "FDE", "PWT")
                ):
                    raise ValueError(f"{source}: missing measurements for {key}")
                seen.add(key)
                records.append(
                    dict(
                        dataset=line["dataset"],
                        K=int(line["K"]),
                        method=NAMES[line["method"]],
                        assignment=line["assignment"],
                        error_unit="px"
                        if line["dataset"] in ("im2flow2act", "tapvid_rgb_stacking")
                        else "mm",
                        ADE=line["ADE"],
                        FDE=line["FDE"],
                        PWT_percent=line["PWT"],
                    )
                )
    if not records:
        raise ValueError(f"No fresh trajectory CSVs in {root}")
    if expected - seen:
        raise ValueError(
            f"Missing {len(expected - seen)} rows in {root}, including {min(expected - seen)}"
        )
    return records


def rollout_id(row):
    return tuple(
        str(row.get(field, ""))
        for field in ("task", "demo", "seed", "horizon", "source_sha256")
    )


def rollouts(roots, output):
    expected = defaultdict(set)
    for row in cohort(COHORTS / "robocasa_rollouts.csv"):
        expected[row["split"]].add(rollout_id(row))
    episodes = {}
    settings = {}
    for root in roots:
        paths = list(root.glob("*/k*/*/demo_*.json"))
        if not paths:
            raise ValueError(f"No episode receipts found in {root}")
        config = json.loads((root / "rollout_config.json").read_text())
        for path in paths:
            record = json.loads(path.read_text())
            if (
                not isinstance(record["success"], bool)
                or not record["timings"]
                or record["steps"] < 1
            ):
                raise ValueError(f"Invalid episode receipt: {path}")
            method = record["method"]
            group = (method, record["split"])
            run = {
                "checkpoints": {
                    name: value
                    for name, value in config["checkpoint_sha256"].items()
                    if name not in ("ours", "ours_language") or name == method
                },
                "cohort": config["cohort_sha256"],
                "max_steps": config["max_steps"],
                "profile_flops": config["profile_flops"],
            }
            if settings.setdefault(group, run) != run:
                raise ValueError(
                    f"Cannot combine different checkpoints or settings for {group}"
                )
            key = tuple(
                record[field] for field in ("method", "K", "task", "demo", "split")
            )
            if key in episodes:
                raise ValueError(f"Duplicate rollout {key}")
            episodes[key] = record
    write_summary(episodes.values(), output / "robocasa_per_task.csv")
    groups = defaultdict(list)
    for entry in episodes.values():
        groups[entry["method"], entry["K"], entry["split"]].append(entry)
    rows = []
    for (method, k, split), items in sorted(groups.items()):
        timings = [row for item in items for row in item["timings"]]
        scores = {
            field: [row[field] for row in timings if row.get(field) is not None]
            for field in (
                "generation_GFLOPs",
                "selection_GFLOPs",
                "generation_ms",
                "selection_ms",
            )
        }
        full = (
            split in expected
            and settings[method, split]["max_steps"] is None
            and {rollout_id(item) for item in items} == expected[split]
        )
        wins = sum(item["success"] for item in items)
        rows.append(
            dict(
                method=method,
                K=k,
                split=split,
                scope="full" if full else "subset",
                successes=wins,
                episodes=len(items),
                success_percent=100 * wins / len(items),
                **{
                    field: mean(values) if values else ""
                    for field, values in scores.items()
                },
            )
        )
    write(output, "robocasa_sweep", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument("--zero-shot", type=Path)
    parser.add_argument("--rollouts", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.trajectory or args.zero_shot or args.rollouts):
        parser.error("Supply trajectory summaries or raw RoboCasa rollout directories")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.trajectory:
        rows = trajectories(args.trajectory, "in_distribution")
        write(
            args.output, "table_2_in_distribution", table_with_gap(equal_k_mean(rows))
        )
        for table, k in enumerate(KS, 9):
            write(
                args.output,
                f"table_{table}_k{k}",
                table_with_gap([row for row in rows if row["K"] == k]),
            )
    if args.zero_shot:
        write(
            args.output,
            "table_3_zero_shot",
            table_with_gap(trajectories(args.zero_shot, "zero_shot")),
        )
    if args.rollouts:
        rollouts(args.rollouts, args.output)


if __name__ == "__main__":
    main()
