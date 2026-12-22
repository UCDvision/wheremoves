"""Cluster upstream motion windows and build the WhereMoves training schedule."""

import argparse
from array import array
from collections import defaultdict
from contextlib import closing
import csv
from io import BytesIO
from itertools import islice
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from .clustering import KS, labels_for
from .sources import asset_arguments, windows
from ..train_selector import SOURCES

SHARD_SIZE = 2048


def add_member(shard, name, data):
    entry = tarfile.TarInfo(name)
    entry.size = len(data)
    shard.addfile(entry, BytesIO(data))


def examples(args):
    default_size = 8192 if args.source == "syn4d" else 2048
    default_repeats = 5 if args.source == "syn4d" else 3
    if args.source == "im2flow2act":
        default_size = max(default_size, 16 * max(args.ks))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    with closing(windows(args)) as source:
        for window in islice(source, args.limit):
            result = labels_for(
                window,
                args.source,
                args.ks,
                device,
                args.sample_size or default_size,
                args.repeats or default_repeats,
                args.seed,
            )
            if result:
                yield window, result


def build(args):
    root = args.output / "train" / args.source
    shards = root / "shards"
    if (root / "index.parquet").exists() or (
        root.parent / "epoch_summary.json"
    ).exists():
        raise ValueError(
            f"Build the regenerated shards before making epoch plans: {root}"
        )
    shards.mkdir(parents=True, exist_ok=True)
    name = f"index-{args.part:05d}-of-{args.parts:05d}.csv"
    if (root / name).exists():
        raise FileExistsError(root / name)
    index, count = None, 0
    with TemporaryDirectory(prefix=".build-", dir=root) as staging:
        staging = Path(staging)
        with (staging / name).open("w", newline="") as stream:
            fields = (
                "query_id",
                "source_id",
                "frame",
                "camera",
                "width",
                "height",
                "k_mask",
            )
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            try:
                for window, labels in examples(args):
                    shard_number = args.part + (count // SHARD_SIZE) * args.parts
                    if count % SHARD_SIZE == 0:
                        if index is not None:
                            index.close()
                            print(
                                f"{args.source} part {args.part}: {count:,} queries clustered",
                                flush=True,
                            )
                        index = tarfile.open(staging / f"{shard_number:05d}.tar", "w")
                    query = shard_number * SHARD_SIZE + count % SHARD_SIZE
                    key = f"q{query:09d}"
                    rgb, targets = BytesIO(), BytesIO()
                    Image.fromarray(window.rgb).save(
                        rgb, format="PNG", compress_level=1
                    )
                    np.savez_compressed(targets, **labels)
                    height, width = window.rgb.shape[:2]
                    mask = sum(
                        1 << i for i, k in enumerate(KS) if f"assignment_{k}" in labels
                    )
                    record = dict(
                        query_id=query,
                        source_id=window.source_id,
                        frame=window.frame,
                        camera=window.camera,
                        width=width,
                        height=height,
                        k_mask=mask,
                    )
                    add_member(index, key + ".png", rgb.getvalue())
                    add_member(index, key + ".npz", targets.getvalue())
                    add_member(index, key + ".json", json.dumps(record).encode())
                    writer.writerow(record)
                    count += 1
            finally:
                if index is not None:
                    index.close()
        published = []
        try:
            for path in sorted(staging.glob("*.tar")):
                output = shards / path.name
                output.hardlink_to(path)
                published.append(output)
            (root / name).hardlink_to(staging / name)
        except BaseException:
            for path in published:
                path.unlink()
            raise
    print(f"{args.source} part {args.part}/{args.parts}: {count:,} queries")


def batches(root):
    groups = defaultdict(lambda: array("i"))
    for ordinal, source in enumerate(SOURCES):
        paths = sorted((root / source).glob("index-*-of-*.csv"))
        if paths:
            parts = {int(path.stem.split("-")[3]) for path in paths}
            if len(parts) != 1 or len(paths) != next(iter(parts)):
                raise ValueError(f"Missing or inconsistent build parts for {source}")
        for path in paths:
            with path.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    mask, query = int(row["k_mask"]), int(row["query_id"])
                    for i, k in enumerate(KS):
                        if mask & (1 << i):
                            groups[
                                ordinal, k, int(row["height"]), int(row["width"])
                            ].append(query)
    return groups


def plan(args):
    train = args.output / "train"
    folder = train / "epoch_plan"
    summary = train / "epoch_summary.json"
    if summary.exists():
        raise FileExistsError(summary)
    groups = batches(train)
    if not groups:
        raise ValueError(f"No eligible training windows under {train}")
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    n = args.batch_size
    num_batches = sum((len(points) + n - 1) // n for points in groups.values())
    epochs = []
    for epoch in range(args.epochs):
        order = rng.permutation(num_batches)
        spec = np.lib.format.open_memmap(
            folder / f"epoch_{epoch}_spec.npy", "w+", np.int32, (num_batches, 3)
        )
        ids = np.lib.format.open_memmap(
            folder / f"epoch_{epoch}_ids.npy", "w+", np.int32, (num_batches, n)
        )
        index = 0
        for (source, k, _, _), queries in sorted(groups.items()):
            shuffled = rng.permutation(np.asarray(queries, dtype=np.int32))
            for start in range(0, len(shuffled), n):
                batch = shuffled[start : start + n]
                row = order[index]
                spec[row] = source, k, len(batch)
                ids[row] = -1
                ids[row, : len(batch)] = batch
                index += 1
        spec.flush()
        ids.flush()
        epochs.append(
            dict(
                epoch=epoch,
                optimizer_steps=(num_batches + args.world_size - 1) // args.world_size,
            )
        )
    temporary = summary.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(
            dict(
                world_size=args.world_size, batch_size=n, seed=args.seed, epochs=epochs
            ),
            indent=2,
        )
        + "\n"
    )
    temporary.replace(summary)
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build", help="Build one source or source partition")
    make.add_argument("source", choices=SOURCES)
    make.add_argument("--input", type=Path, required=True)
    make.add_argument("--output", type=Path, required=True)
    make.add_argument("--format", choices=("native", "windows"), default="native")
    make.add_argument("--part", type=int, default=0)
    make.add_argument("--parts", type=int, default=1)
    make.add_argument(
        "--limit", type=int, help="Maximum query windows to read from this part"
    )
    make.add_argument("--ks", nargs="+", type=int, choices=KS, default=KS)
    make.add_argument("--seed", type=int, default=125)
    make.add_argument("--device")
    make.add_argument("--sample-size", type=int)
    make.add_argument("--repeats", type=int)
    make.add_argument(
        "--syn4d-code", type=Path, help="Path to the upstream code/visualizer"
    )
    make.add_argument("--syn4d-metadata", type=Path)
    make.add_argument(
        "--scenes", nargs="+", help="Limit the Syn4D build to these scenes"
    )
    asset_arguments(make)

    schedule = commands.add_parser(
        "plan", help="Make epoch plans for the generated shards"
    )
    schedule.add_argument("--output", type=Path, required=True)
    schedule.add_argument("--seed", type=int, default=125)
    schedule.add_argument("--world-size", type=int, default=8)
    schedule.add_argument("--batch-size", type=int, default=32)
    schedule.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    if args.command == "plan":
        if min(args.world_size, args.batch_size, args.epochs) < 1:
            schedule.error(
                "The world size, batch size and epoch count must be positive"
            )
        plan(args)
    else:
        if not 0 <= args.part < args.parts or args.parts > 99999:
            make.error(
                "--part is zero-based and must be smaller than --parts (at most 99999)"
            )
        if any(
            value is not None and value < 1
            for value in (args.limit, args.repeats, args.sample_size)
        ):
            make.error("--limit, --repeats and --sample-size must be positive")
        build(args)


if __name__ == "__main__":
    main()
