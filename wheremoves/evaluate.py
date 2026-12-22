"""Run point-selection and motion-grouping evaluation on released windows."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
import csv
import hashlib
import json
from itertools import islice
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

from . import data as release
from . import libero_oracle, rectangular_dino, stereo4d
from .center_dino_static import dino_static_selection
from .center_metrics import (
    PWT_2D,
    PWT_3D,
    displacement_tracks,
    pairwise_ade,
    score_assignment,
)
from .center_selection import (
    MODELS,
    extract_features,
    feature_clusters,
    oracle_selection,
    stable_seed,
    uniform_selection,
)
from .selector import load_selector, model_image
from .shared_oracle import oracle_selection as shared_oracle
from .snap_cap import (
    Selection,
    nearest_query_pixels,
    observed_center_displacements,
    random_pixel_selection,
    target_indices,
)

METHODS = ("ours", "random", "grid", "dinov2", "dinov3", "oracle")
METRICS = ("ADE", "FDE", "PWT")


class Scorer:
    def __init__(self, window, device):
        self.device = device
        self.motion = displacement_tracks(window["tracks"])
        self.support = window["visibility"][:, 1:].astype(bool)
        self.targets = np.flatnonzero(window["moving"] & self.support.any(1))
        self.x = self.motion[self.targets]
        self.mask = self.support[self.targets]
        self.zero = np.zeros_like(self.motion[:1])
        self.zero_cost = None
        self.thresholds = PWT_2D if self.motion.shape[-1] == 2 else PWT_3D

    def evaluate(self, selection):
        selected, _ = selection.capped(5)
        keep = target_indices(self.targets, selected)
        if not len(keep):
            return None
        centers = observed_center_displacements(self.motion, selected)
        motion, support = self.motion[keep], self.support[keep]
        chunk = max(
            64,
            min(1024, 64 * 1024**2 // (len(selected) * np.prod(motion.shape[1:]) * 8)),
        )
        costs = pairwise_ade(
            motion, centers, support, device=self.device, chunk_size=chunk
        )
        closest = costs.argmin(1).cpu().numpy()
        labels = np.where(
            selection.labels[keep] < 0, len(selected), selection.labels[keep]
        )
        return {
            "C": score_assignment(motion, centers, closest, support, self.thresholds),
            "C+NN": score_assignment(
                motion,
                np.concatenate((centers, self.zero)),
                labels,
                support,
                self.thresholds,
            ),
        }


def grid_selection(xy, h, w, k, tree, *, distinct):
    if distinct:
        selected, labels, shape = uniform_selection(xy, w, h, k)
        rows, columns = shape["rows"], shape["columns"]
    else:
        rows = max(r for r in range(1, int(np.sqrt(k)) + 1) if k % r == 0)
        columns = k // rows
        labels = np.minimum(
            ((xy[:, 1] + 0.5) * rows / h).astype(int), rows - 1
        ) * columns + np.minimum(
            ((xy[:, 0] + 0.5) * columns / w).astype(int), columns - 1
        )
    proposals = np.array(
        [
            [(c + 0.5) * w / columns - 0.5, (r + 0.5) * h / rows - 0.5]
            for r in range(rows)
            for c in range(columns)
        ]
    )
    if distinct:
        distance = np.linalg.norm(xy[selected] - proposals, axis=1)
    else:
        selected, distance = nearest_query_pixels(xy, proposals, tree)
    return Selection(proposals, selected, distance, labels)


def dino_selection(features, xy, w, h, method, k, seed):
    medoids, patch_labels, _ = feature_clusters(features, k, seed)
    selected, _, labels, info = dino_static_selection(
        xy, w, h, method, medoids, patch_labels
    )
    distance = np.asarray(
        [np.inf if value is None else value for value in info["snap_distance_px"]]
    )
    return Selection(np.asarray(info["raw_patch_centers"]), selected, distance, labels)


def rgb_selection(model, image, top, xy, tree, h, w, k, device):
    autocast = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )
    with autocast:
        y, x, dense, points = model(image, k)
    proposals = model.pixel_coordinates(y, x, h, w)[0].float().cpu().numpy()
    selected, distances = nearest_query_pixels(xy, proposals, tree)
    queries = F.normalize(dense[0, xy[:, 1] + top, xy[:, 0]].float(), dim=-1)
    centers = F.normalize(points[0].float(), dim=-1)
    labels = (queries @ centers.T).argmax(1).cpu().numpy()
    labels[labels == k] = -1
    return Selection(proposals, selected, distances, labels)


def input_identity(dataset, source):
    if dataset == "libero":
        return "/".join(
            str(source[field]) for field in ("suite", "task", "demo", "query")
        )
    return source.get("id") or source["file"]


def zero_shot_ids(dataset, manifest):
    with manifest.open(encoding="utf-8") as stream:
        return {
            input_identity(dataset, source)
            for source in map(json.loads, stream)
            if dataset != "libero"
            or source["suite"] in ("libero_spatial", "libero_object")
        }


def grouping(dataset, source):
    if dataset == "libero":
        return source["suite"], source["task"], source["demo"]
    if dataset == "cmu_panoptic":
        return source["category"], source["sequence"]
    if dataset == "stereo4d":
        return (source["file"].rsplit("_", 1)[0],)
    if dataset == "tapvid_rgb_stacking":
        return (source["video_index"],)
    episode = source.get("episode", source.get("sequence", "").rsplit("_", 1)[0])
    return source["task"], str(episode)


def zero_seed(seed):
    return int(hashlib.sha256(seed.encode()).hexdigest()[:16], 16)


def libero_seed(*parts):
    value = "|".join(map(str, parts))
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "little")


@torch.inference_mode()
def evaluate_window(window, source, dataset, split, ks, methods, model, dino, device):
    xy = window["xy"]
    if len(xy) < min(ks):
        return []
    h, w = window["rgb"].shape[:2]
    name = input_identity(dataset, source)
    tree = cKDTree(xy)
    feature_extractor = (
        rectangular_dino.extract_features
        if dataset == "cmu_panoptic"
        else extract_features
    )
    features = feature_extractor(dino, window["rgb"], device)
    image, top = (
        model_image(window["rgb"], dataset, device) if model is not None else (None, 0)
    )
    ind = split == "in_distribution"
    shared_targets = not ind and dataset != "libero"
    output = []
    for k in ks:
        if len(xy) < k:
            continue
        selections = []
        if "ours" in methods:
            selections.append(
                ("ours", rgb_selection(model, image, top, xy, tree, h, w, k, device))
            )
        if "grid" in methods:
            selections.append(("grid", grid_selection(xy, h, w, k, tree, distinct=ind)))
        for method, feature in features.items():
            # Keep the original DINO seed prefixes to reproduce the clustering
            # initializations across the zero-shot benchmarks.
            if dataset == "cmu_panoptic":
                seed = libero_seed("dexycb_dino", name, k)
                selection = rectangular_dino.select(feature, xy, k, seed)
            else:
                if ind:
                    seed = stable_seed(125, dataset, name, method, k, 0)
                else:
                    prefix = "dino" if dataset == "libero" else "dexycb_dino"
                    seed = libero_seed(prefix, name, method, k)
                selection = dino_selection(feature, xy, w, h, method, k, seed)
            selections.append((method, selection))
        if "random" in methods:
            for repeat in range(10 if ind else 1):
                if ind:
                    rng = np.random.default_rng(
                        stable_seed(125, dataset, name, "random", k, repeat)
                    )
                    rng.choice(len(xy), k, replace=False)
                    seed = stable_seed(125, dataset, name, "random_pixel_v1", k, repeat)
                elif dataset == "libero":
                    rng = np.random.default_rng(libero_seed("random_labels", name, k))
                    seed = libero_seed("random_pixels", name, k)
                else:
                    rng = np.random.default_rng(zero_seed(f"labels|{name}|{k}"))
                    seed = zero_seed(f"pixels|{name}|{k}")
                labels = rng.integers(0, k, len(xy))
                selections.append(
                    ("random", random_pixel_selection(xy, w, h, k, seed, labels, tree))
                )

        scored_window = window
        if shared_targets:
            moving = window["moving"].copy()
            for _, selection in selections:
                selected, accepted = selection.capped(5)
                moving[selected[accepted]] = False
            scored_window = dict(window, moving=moving)
        scorer = Scorer(scored_window, device)
        if not len(scorer.targets):
            continue
        if "oracle" in methods:
            if shared_targets:
                scorer.zero_cost = pairwise_ade(
                    scorer.x, scorer.zero, scorer.mask, device=device
                )
                selections.append(("oracle", shared_oracle(scored_window, scorer, k)))
            elif dataset == "libero" and len(scorer.targets) >= k:
                seed = libero_seed("oracle", name, k)
                selections.append(("oracle", libero_oracle.select(xy, scorer, k, seed)))
            elif len(scorer.targets) >= k:
                seed = stable_seed(125, dataset, name, "oracle", k, 0)
                local, labels, _ = oracle_selection(
                    scorer.x,
                    scorer.mask,
                    k,
                    seed,
                    device,
                    sample_size=2048,
                    repeats=3,
                    chunk_size=64,
                )
                selected = scorer.targets[local]
                dense = np.full(len(xy), -1, dtype=np.int64)
                dense[scorer.targets] = labels
                selections.append(
                    ("oracle", Selection(xy[selected], selected, np.zeros(k), dense))
                )
        scores = defaultdict(list)
        for method, selection in selections:
            result = scorer.evaluate(selection)
            if result is None:
                continue
            for assignment, metrics in result.items():
                for metric in METRICS:
                    if metrics[metric] is not None:
                        scores[method, assignment, metric].append(metrics[metric])
        for (method, assignment, metric), values in scores.items():
            scale = (
                100.0
                if metric == "PWT"
                else (1000.0 if window["tracks"].shape[-1] == 3 else 1.0)
            )
            output.append(
                (k, method, assignment, metric, float(np.mean(values)) * scale)
            )
    return output


def hierarchical_mean(values):
    """Average windows within the innermost group, then weight groups equally."""
    if all(len(group) == 1 for group in values):
        return float(np.mean([np.mean(items) for items in values.values()]))
    parent = defaultdict(list)
    for group, items in values.items():
        parent[group[:-1]].append(float(np.mean(items)))
    return hierarchical_mean(parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", choices=("in_distribution", "zero_shot"), default="in_distribution"
    )
    parser.add_argument(
        "--dataset", choices=release.IN_DISTRIBUTION + release.ZERO_SHOT, required=True
    )
    parser.add_argument("--ks", nargs="+", type=int)
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--selector", type=Path, help="Path to standard/model.safetensors"
    )
    parser.add_argument(
        "--dataset-root", type=Path, help="Optional local dataset mirror"
    )
    parser.add_argument(
        "--dataset-revision", help="Optional Hugging Face dataset revision"
    )
    parser.add_argument(
        "--model-revision", help="Optional Hugging Face models revision"
    )
    parser.add_argument(
        "--shards", nargs="+", type=int, help="Use only the listed shard indices"
    )
    parser.add_argument("--limit", type=int, help="Maximum number of evaluated windows")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    ind = args.split == "in_distribution"
    valid = release.IN_DISTRIBUTION if ind else release.ZERO_SHOT
    if args.dataset not in valid:
        parser.error("Choose a dataset from the requested split")
    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")
    if args.shards is not None and (
        min(args.shards) < 0 or len(set(args.shards)) != len(args.shards)
    ):
        parser.error("Shard indices must be unique and nonnegative")
    allowed_k = release.PAPER_K if ind else (8,)
    ks = sorted(set(args.ks or allowed_k))
    if not set(ks) <= set(allowed_k):
        parser.error(f"Allowed K values: {allowed_k}")
    methods = set(args.methods or METHODS)
    if not ind and args.dataset != "libero" and not set(METHODS[:-1]) <= methods:
        parser.error("Shared-target evaluation requires all five non-oracle methods")
    device = torch.device(args.device)
    if args.dataset == "stereo4d" and device.type == "cuda":
        # Match the convolution backend used for the paper's BF16 query features.
        torch.backends.cudnn.enabled = False
    model = None
    selector_sha256 = ""
    if "ours" in methods:
        weights = args.selector or release.artifact(
            release.MODEL_REPO,
            "standard/model.safetensors",
            revision=args.model_revision,
        )
        selector_sha256 = release.sha256_file(weights)
        model = load_selector(weights, device)
    dino = {}
    names = sorted(methods.intersection(MODELS))
    if names and args.dataset == "cmu_panoptic":
        dino = rectangular_dino.load_models(device)
    elif names:
        import timm

        for method in names:
            dino[method] = (
                timm.create_model(
                    MODELS[method][0], pretrained=True, img_size=(448, 448)
                )
                .eval()
                .to(device)
            )
    cohort = None
    if ind:
        cohort = release.read_cohort(
            release.artifact(
                release.DATASET_REPO,
                f"{args.split}/{args.dataset}/per_k.jsonl",
                root=args.dataset_root,
                revision=args.dataset_revision,
                dataset=True,
            )
        )
    # Table 3 pairs the released query images with MolmoMotion annotations.
    stereo = (
        stereo4d.Stereo4D(args.dataset_root) if args.dataset == "stereo4d" else None
    )
    windows = (
        window
        for shard in release.shards(
            args.split,
            args.dataset,
            shard_indices=args.shards,
            root=args.dataset_root,
            revision=args.dataset_revision,
        )
        for window in release.windows(
            shard, tracks_for=stereo.tracks if stereo else None
        )
    )
    if args.dataset == "libero":
        windows = (
            window
            for window in windows
            if window[0]["source"]["suite"] in ("libero_spatial", "libero_object")
        )
    if ind:
        windows = (
            window
            for window in windows
            if cohort[window[0]["source"]["id"]].intersection(ks)
        )

    totals = defaultdict(lambda: defaultdict(list))
    seen = set()
    for metadata, window in islice(windows, args.limit):
        source = metadata["source"]
        identity = input_identity(args.dataset, source)
        if identity in seen:
            raise ValueError(f"Duplicate window {identity}")
        seen.add(identity)
        window_ks = [k for k in ks if not ind or k in cohort[identity]]
        group = grouping(args.dataset, source)
        scores = evaluate_window(
            window,
            source,
            args.dataset,
            args.split,
            window_ks,
            methods,
            model,
            dino,
            device,
        )
        for k, method, assignment, metric, value in scores:
            totals[k, method, assignment, metric][group].append(value)
        if len(seen) % 100 == 0:
            print(f"Evaluated {len(seen)} windows", flush=True)

    if not totals:
        parser.error("No scorable windows; check the dataset, shards and K values")
    full = args.shards is None and args.limit is None
    if full:
        expected = (
            {name for name, scored_ks in cohort.items() if scored_ks.intersection(ks)}
            if ind
            else zero_shot_ids(
                args.dataset,
                release.artifact(
                    release.DATASET_REPO,
                    f"{args.split}/{args.dataset}/windows.jsonl",
                    root=args.dataset_root,
                    revision=args.dataset_revision,
                    dataset=True,
                ),
            )
        )
        if seen != expected:
            raise ValueError(
                f"Window mismatch: {len(expected - seen)} missing, {len(seen - expected)} unexpected"
            )
    rows = defaultdict(dict)
    for (k, method, assignment, metric), values in sorted(totals.items()):
        rows[k, method, assignment][metric] = hierarchical_mean(values)
        rows[k, method, assignment][f"{metric}_windows"] = sum(
            map(len, values.values())
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = (
        "split",
        "scope",
        "selector_sha256",
        "track_source",
        "dataset",
        "K",
        "method",
        "assignment",
        *METRICS,
        *(f"{name}_windows" for name in METRICS),
    )
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for (k, method, assignment), values in sorted(rows.items()):
            writer.writerow(
                dict(
                    dataset=args.dataset,
                    selector_sha256=selector_sha256,
                    track_source=stereo4d.PROTOCOL if stereo else "wheremoves",
                    split=args.split,
                    scope="full" if full else "subset",
                    K=k,
                    method=method,
                    assignment=assignment,
                    **values,
                )
            )
    print(f"Wrote {len(rows)} rows from {len(seen)} windows to {args.output}")


if __name__ == "__main__":
    main()
