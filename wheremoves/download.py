"""Download public WhereMoves shards, model weights, or RoboCasa v0.2 archives."""

import argparse
import json
from pathlib import Path
import subprocess

from .data import DATASET_REPO, DATASET_REVISION, MODEL_REPO, MODEL_REVISION

ROBOCASA_REGISTRY = Path(__file__).parent / "robocasa/cohorts/robocasa_downloads.json"


def robocasa_download(root, kinds, tasks):
    import h5py

    registry = json.loads(ROBOCASA_REGISTRY.read_text())
    for kind in kinds:
        unknown = set(tasks or ()) - registry[kind].keys()
        if unknown:
            raise ValueError(f"Unknown RoboCasa tasks: {sorted(unknown)}")
        for task in tasks or registry[kind]:
            output = root / kind / (task + ".hdf5")
            if not output.exists():
                output.parent.mkdir(parents=True, exist_ok=True)
                temporary = output.with_suffix(".hdf5.part")
                subprocess.run(
                    [
                        "curl",
                        "--fail",
                        "--location",
                        "--retry",
                        "5",
                        "--continue-at",
                        "-",
                        "--output",
                        str(temporary),
                        registry[kind][task],
                    ],
                    check=True,
                )
                with h5py.File(temporary, "r") as archive:
                    if not len(archive["data"]):
                        raise ValueError(f"No demonstrations in {temporary}")
                temporary.replace(output)
            print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "artifact", choices=("selector-train", "trajectory-eval", "models", "robocasa")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--datasets", nargs="+", help="Limit a Hugging Face download to these datasets"
    )
    parser.add_argument(
        "--shards",
        type=int,
        nargs="+",
        help="Download only selected shard indices per dataset",
    )
    parser.add_argument(
        "--tasks", nargs="+", help="Limit a RoboCasa download to these tasks"
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=("human", "mimicgen"),
        default=("human", "mimicgen"),
    )
    args = parser.parse_args()
    if args.artifact == "robocasa":
        robocasa_download(args.output, args.sources, args.tasks)
        return

    from huggingface_hub import snapshot_download

    if args.artifact == "models":
        repo, repo_type, revision = MODEL_REPO, "model", MODEL_REVISION
        patterns = [
            "*/model.safetensors",
            "robocasa/*/config.json",
            "checkpoints.json",
            "LICENSE.md",
            "README.md",
        ]
    else:
        repo, repo_type, revision = DATASET_REPO, "dataset", DATASET_REVISION
        sections = (
            ("train",)
            if args.artifact == "selector-train"
            else ("in_distribution", "zero_shot")
        )
        patterns = []
        if args.artifact == "selector-train":
            patterns += ["train/epoch_plan/*", "train/epoch_summary.json"]
        datasets = args.datasets or ("*",)
        for section in sections:
            for name in datasets:
                manifest = {
                    "train": "index.parquet",
                    "in_distribution": "per_k.jsonl",
                    "zero_shot": "windows.jsonl",
                }[section]
                patterns.append(f"{section}/{name}/{manifest}")
                patterns.extend(
                    f"{section}/{name}/shards/{index:05d}.tar"
                    for index in args.shards or ()
                )
                if args.shards is None:
                    patterns.append(f"{section}/{name}/shards/*.tar")
    snapshot_download(
        repo,
        repo_type=repo_type,
        revision=revision,
        allow_patterns=patterns,
        local_dir=args.output,
    )
    print(args.output)


if __name__ == "__main__":
    main()
