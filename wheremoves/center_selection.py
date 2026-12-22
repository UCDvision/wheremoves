"""Reproducible image and trajectory selectors for the multi-K benchmark."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
import torch.nn.functional as F

from .center_metrics import pairwise_ade

MODELS = {
    "dinov2": ("vit_small_patch14_dinov2.lvd142m", 14),
    "dinov3": ("vit_small_patch16_dinov3.lvd1689m", 16),
}


class UnavailableSelection(ValueError):
    pass


def stable_seed(*parts):
    return int.from_bytes(
        hashlib.sha256("\0".join(map(str, parts)).encode()).digest()[:8], "little"
    )


def uniform_selection(xy, width, height, k):
    """Use K equal-area rectangular sections, as close to square as possible."""
    if len(xy) < k:
        raise UnavailableSelection("fewer valid points than K")
    _, rows, columns = min(
        (abs(math.log((width / columns) / (height / rows))), rows, columns)
        for rows in range(1, k + 1)
        if k % rows == 0
        for columns in [k // rows]
    )
    labels = np.minimum(
        ((xy[:, 1] + 0.5) * rows / height).astype(int), rows - 1
    ) * columns + np.minimum(
        ((xy[:, 0] + 0.5) * columns / width).astype(int), columns - 1
    )
    selected, unavailable = [], np.zeros(len(xy), bool)
    for r in range(rows):
        for c in range(columns):
            target = np.array(
                [(c + 0.5) * width / columns - 0.5, (r + 0.5) * height / rows - 0.5]
            )
            distances = np.square(xy - target).sum(1)
            distances[unavailable] = np.inf
            chosen = int(distances.argmin())
            selected.append(chosen)
            unavailable[chosen] = True
    return np.asarray(selected), labels, {"rows": rows, "columns": columns}


def load_dino_models(device):
    import timm

    return {
        key: timm.create_model(name, pretrained=True, img_size=(448, 448))
        .eval()
        .to(device)
        for key, (name, _) in MODELS.items()
    }


@torch.inference_mode()
def extract_features(models, rgb, device):
    image = (
        torch.as_tensor(np.array(rgb, copy=True, order="C"), device=device)
        .permute(2, 0, 1)[None]
        .float()
        / 255
    )
    image = F.interpolate(
        image, (448, 448), mode="bicubic", align_corners=False, antialias=True
    )
    image = (
        image - image.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    ) / image.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    result = {}
    for name, model in models.items():
        tokens = model.forward_features(image)
        result[name] = F.normalize(tokens[0, model.num_prefix_tokens :].float(), dim=-1)
    return result


def _distances(x, centers):
    return (
        x.square().sum(1, keepdim=True)
        + centers.square().sum(1)[None]
        - 2 * x @ centers.T
    ).clamp_min_(0)


@torch.inference_mode()
def feature_clusters(features, k, seed, restarts=5, iterations=50):
    """K-means++ with distinct representative patches belonging to each cluster."""
    x = features.float()
    if len(x) < k:
        raise UnavailableSelection("fewer feature patches than K")
    generator = torch.Generator(device=x.device).manual_seed(seed)
    best = None
    for _ in range(restarts):
        first = int(torch.randint(len(x), (), generator=generator, device=x.device))
        ids = [first]
        nearest = (x - x[first]).square().sum(1)
        for _ in range(1, k):
            nearest[ids] = 0
            if nearest.sum() == 0:
                remaining = torch.ones(len(x), device=x.device, dtype=torch.bool)
                remaining[ids] = False
                new = int(torch.where(remaining)[0][0])
            else:
                new = int(torch.multinomial(nearest, 1, generator=generator))
            ids.append(new)
            nearest = torch.minimum(nearest, (x - x[new]).square().sum(1))
        centers = x[ids].clone()
        previous = None
        for _ in range(iterations):
            distances = _distances(x, centers)
            labels = distances.argmin(1)
            counts = torch.bincount(labels, minlength=k)
            if (counts == 0).any():
                # Split distinct points from populated clusters to repair empties.
                ranked = distances.min(1).values.argsort(descending=True)
                for empty in torch.where(counts == 0)[0].tolist():
                    available = ranked[counts[labels[ranked]] > 1]
                    index = available[0]
                    counts[labels[index]] -= 1
                    labels[index] = empty
                    counts[empty] += 1
            sums = torch.zeros_like(centers)
            sums.index_add_(0, labels, x)
            centers = sums / counts[:, None]
            if previous is not None and torch.equal(labels, previous):
                break
            previous = labels.clone()
        distances = _distances(x, centers)
        objective = float(
            distances[torch.arange(len(x), device=x.device), labels].mean()
        )
        if best is None or objective < best[0]:
            medoids = []
            for cluster in range(k):
                members = torch.where(labels == cluster)[0]
                medoids.append(int(members[distances[members, cluster].argmin()]))
            best = objective, np.asarray(medoids), labels.cpu().numpy()
    return best[1], best[2], best[0]


def dino_selection(
    xy, width, height, model_name, representative_patches, patch_labels, invalid_policy
):
    grid = 448 // MODELS[model_name][1]
    pixel_patch_x = np.clip(((xy[:, 0] + 0.5) * grid / width).astype(int), 0, grid - 1)
    pixel_patch_y = np.clip(((xy[:, 1] + 0.5) * grid / height).astype(int), 0, grid - 1)
    labels = patch_labels[pixel_patch_y * grid + pixel_patch_x]
    targets = np.stack(
        (
            (representative_patches % grid + 0.5) * width / grid - 0.5,
            (representative_patches // grid + 0.5) * height / grid - 0.5,
        ),
        axis=1,
    )
    targets = np.rint(targets).astype(int)
    selected, adjustments = [], []
    for cluster, target in enumerate(targets):
        members = np.flatnonzero(labels == cluster)
        if not len(members):
            raise UnavailableSelection(
                f"feature cluster {cluster} has no recoverable pixel trajectory"
            )
        distances = np.square(xy[members] - target).sum(1)
        index = int(members[distances.argmin()])
        adjustment = float(np.linalg.norm(xy[index] - target))
        if invalid_policy == "exact" and adjustment > 1e-4:
            raise UnavailableSelection(
                f"feature cluster {cluster} patch-center trajectory unavailable"
            )
        selected.append(index)
        adjustments.append(adjustment)
    return (
        np.asarray(selected),
        labels,
        {
            "raw_patch_centers": targets.tolist(),
            "snap_distance_px": adjustments,
            "adjusted_centers": int(np.count_nonzero(np.asarray(adjustments) > 1e-4)),
        },
    )


@torch.inference_mode()
def oracle_selection(
    displacements,
    visibility,
    k,
    seed,
    device,
    *,
    squared=False,
    sample_size=2048,
    repeats=3,
    chunk_size=256,
):
    """CLARA with target-masked ADE, followed by full-population assignment.

    Visibility can make the dissimilarity asymmetric. Medoid updates minimize
    columns (sum over target members), retaining that directed objective.
    """
    n = len(displacements)
    if n < k:
        raise UnavailableSelection("fewer moving targets with future visibility than K")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(repeats):
        sample = rng.choice(n, min(n, max(sample_size, 2 * k)), replace=False)
        matrix = pairwise_ade(
            displacements[sample],
            displacements[sample],
            visibility[sample],
            device=device,
            squared=squared,
            chunk_size=chunk_size,
        )
        selected = torch.as_tensor(
            rng.choice(len(sample), k, replace=False), device=device
        )
        for _ in range(30):
            labels = matrix[:, selected].argmin(1)
            updated = selected.clone()
            for cluster in range(k):
                members = torch.where(labels == cluster)[0]
                if len(members):
                    costs = matrix[members][:, members].sum(0)
                    updated[cluster] = members[costs.argmin()]
            # Equal trajectories can leave an empty cluster's medoid inside
            # another cluster. Preserve K distinct source indices on ties.
            used = set()
            for cluster in range(k):
                value = int(updated[cluster])
                if value in used:
                    candidates = [
                        i
                        for i in range(len(sample))
                        if i not in used and i not in updated[cluster + 1 :].tolist()
                    ]
                    value = candidates[0]
                    updated[cluster] = value
                used.add(value)
            if torch.equal(updated, selected):
                break
            selected = updated
        medoids = sample[selected.cpu().numpy()]
        full = pairwise_ade(
            displacements,
            displacements[medoids],
            visibility,
            device=device,
            squared=squared,
            chunk_size=chunk_size,
        )
        labels = full.argmin(1)
        # A medoid has zero distance to itself. Resolve exact duplicate-motion
        # ties in favor of its own slot, giving K nonempty clusters.
        labels[torch.as_tensor(medoids, device=device)] = torch.arange(k, device=device)
        objective = float(full.min(1).values.mean())
        if best is None or objective < best[0]:
            best = objective, medoids, labels.cpu().numpy()
    return (
        best[1],
        best[2],
        {
            "clara_ade": best[0],
            "sample_size": sample_size,
            "repeats": repeats,
            "nonempty_clusters": len(np.unique(best[2])),
        },
    )
