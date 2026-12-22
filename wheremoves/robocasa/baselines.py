"""RoboCasa image baselines with a 5-pixel snap cap and fixed policy point budget."""

import hashlib
import math
import numpy as np

from .datasets import seed_for


def sample_cluster_members(labels, medoids, rng, total=256):
    """Keep each medoid and distribute the remaining points across clusters."""
    per_cluster, remainder = divmod(total, len(medoids))
    if remainder:
        raise ValueError("The matched baseline requires equal per-center budgets")
    selected, parents = [], []
    for cluster, medoid in enumerate(medoids):
        remaining = np.flatnonzero(labels == cluster)
        remaining = remaining[remaining != medoid]
        take = min(per_cluster - 1, len(remaining))
        chosen = [int(medoid)]
        if take:
            chosen.extend(rng.choice(remaining, size=take, replace=False).tolist())
        selected.extend(chosen)
        parents.extend([cluster] * len(chosen))
    if len(selected) < total:
        remaining = np.setdiff1d(np.arange(len(labels)), selected)
        extra = rng.choice(remaining, total - len(selected), replace=False)
        selected.extend(extra.tolist())
        parents.extend(labels[extra].tolist())
    return np.asarray(selected, np.int64), np.asarray(parents, np.int64)


def random_children(centers, candidates, rng, total=256):
    """Pair each center with an equal number of randomly sampled pixels."""
    k = len(centers)
    remaining = np.setdiff1d(np.arange(candidates), centers[centers >= 0])
    count = total - k
    if count and not len(remaining):
        raise ValueError("No physical targets available for random upsampling")
    children = rng.choice(remaining, count, replace=len(remaining) < count).reshape(
        k, total // k - 1
    )
    selected = np.concatenate([np.r_[centers[c], children[c]] for c in range(k)])
    return selected, np.repeat(np.arange(k), total // k)


def uniform_groups(width, height, rows, columns, count):
    """Place a regular grid of `count` points inside each image cell."""
    # Im2Flow2Act uses a 4x4 grid for 16 points. For other budgets,
    # choose the grid dimensions that give the most even pixel spacing.
    if count == 16:
        nr = nc = 4
    else:
        _, nr, nc = min(
            (abs(math.log((width / columns / c) / (height / rows / r))), r, c)
            for r in range(1, count + 1)
            if count % r == 0
            for c in [count // r]
        )
    result = []
    for r in range(rows):
        for c in range(columns):
            x0, x1 = c * width / columns, (c + 1) * width / columns
            y0, y1 = r * height / rows, (r + 1) * height / rows
            xs = np.rint((np.arange(nc) + 0.5) * (x1 - x0) / nc + x0 - 0.5)
            ys = np.rint((np.arange(nr) + 0.5) * (y1 - y0) / nr + y0 - 0.5)
            result.append(np.asarray([(x, y) for y in ys for x in xs], np.int64))
    return result


def snap_members(raw, parents, pixels, labels, maximum=5):
    """Keep the metric evaluator's cell/feature-cluster membership on snapping."""
    from ..snap_cap import nearest_query_pixels

    selected = np.full(len(raw), -1, np.int64)
    for parent in np.unique(parents):
        slots = np.flatnonzero(parents == parent)
        members = np.flatnonzero(labels == parent)
        if not len(members):
            continue
        local, distance = nearest_query_pixels(pixels[members], raw[slots])
        accepted = distance <= maximum
        selected[slots[accepted]] = members[local[accepted]]
    return selected


def plan(selector, rgb, pixels, k, seed, total=256):
    """Select exactly K query slots; only their generated motions are copied."""
    import torch
    from ..center_selection import (
        uniform_selection,
        extract_features,
        feature_clusters,
        MODELS,
        stable_seed,
    )
    from ..center_dino_static import dino_static_selection
    from ..snap_cap import Selection, random_pixel_selection

    method = selector.method
    height, width = rgb.shape[:2] if rgb is not None else (128, 128)
    metadata = dict(selector=method, candidate_pixels=len(pixels), snap_cap_px=5)
    medoids = patch_labels = None
    if method == "random":
        rng = np.random.default_rng(seed)
        # Preserve the metric evaluator's independent assignment stream.
        rng.choice(len(pixels), k, replace=False)
        labels = rng.integers(0, k, len(pixels))
        selection = random_pixel_selection(
            pixels, width, height, k, stable_seed(seed, "random_pixel_v1"), labels
        )
    elif method == "uniform":
        centers, labels, shape = uniform_selection(pixels, width, height, k)
        rows, columns = shape["rows"], shape["columns"]
        raw = np.asarray(
            [
                [(c + 0.5) * width / columns - 0.5, (r + 0.5) * height / rows - 0.5]
                for r in range(rows)
                for c in range(columns)
            ]
        )
        selection = Selection(
            raw, centers, np.linalg.norm(pixels[centers] - raw, axis=1), labels
        )
        metadata.update(shape)
    else:
        with torch.inference_mode(), torch.autocast(
            "cuda", enabled=False
        ), torch.backends.cudnn.flags(enabled=False):
            features = extract_features({method: selector.model}, rgb, selector.device)[
                method
            ]
            medoids, patch_labels, objective = feature_clusters(
                features, k, seed, restarts=5, iterations=50
            )
        centers, _, labels, meta = dino_static_selection(
            pixels, width, height, method, medoids, patch_labels
        )
        distances = np.asarray(
            [np.inf if x is None else x for x in meta["snap_distance_px"]]
        )
        selection = Selection(
            np.asarray(meta["raw_patch_centers"]), centers, distances, labels
        )
        metadata.update(
            meta, feature_objective=objective, feature_patches=len(features)
        )
    centers, accepted = selection.capped(5)
    child_rng = np.random.default_rng(seed_for(seed, "im2_baseline_children"))
    if k == total:
        targets, parents = centers.copy(), np.arange(k)
        fill_rule = "direct_generated_centers"
    elif method == "random":
        targets, parents = random_children(centers, len(pixels), child_rng, total)
        fill_rule = "random_children_even_parent_counts"
    elif method == "uniform":
        groups = uniform_groups(width, height, rows, columns, total // k)
        raw, parents = [], []
        for c, group in enumerate(groups):
            # Replace the innermost grid point with the selected center
            # so each cell keeps its point budget.
            replaced = np.linalg.norm(group - group.mean(0), axis=1).argmin()
            raw.extend([selection.raw_xy[c], *np.delete(group, replaced, axis=0)])
            parents.extend([c] * (total // k))
        parents = np.asarray(parents, np.int64)
        targets = snap_members(np.asarray(raw), parents, pixels, labels)
        targets[np.arange(k) * (total // k)] = centers
        fill_rule = "uniform_grid_inside_each_image_cell"
    else:
        chosen, parents = sample_cluster_members(
            patch_labels, medoids, child_rng, total
        )
        grid = 448 // MODELS[method][1]
        raw = np.rint(
            np.stack(
                (
                    (chosen % grid + 0.5) * width / grid - 0.5,
                    (chosen // grid + 0.5) * height / grid - 0.5,
                ),
                -1,
            )
        ).astype(np.int64)
        targets = snap_members(raw, parents, pixels, labels)
        # Mandatory representative patches must use precisely the metric center.
        for c, medoid in enumerate(medoids):
            targets[chosen == medoid] = centers[c]
        metadata["selected_patch_indices"] = chosen.tolist()
        fill_rule = "uniform_patch_members_inside_each_feature_cluster"
    metadata.update(
        center_raw_pixels=selection.raw_xy.tolist(),
        center_attempted_point_indices=selection.selected.tolist(),
        snap_distance_px=[
            float(d) if np.isfinite(d) else None for d in selection.distance
        ],
        accepted_center_mask=accepted.tolist(),
        static_fallback_count=int((~accepted).sum()),
        static_fallback_mask=(~accepted).tolist(),
        selected_point_indices=centers.tolist(),
        missing_trajectory_policy="snap within 5 pixels; missing or rejected centers supply zero displacement",
        upsampling_rule=fill_rule,
        target_valid_mask=(targets >= 0).tolist(),
        parent_counts=np.bincount(parents, minlength=k).tolist(),
        unique_selected_points=int(len(np.unique(targets[targets >= 0]))),
        parent_indices_sha256=hashlib.sha256(
            parents.astype("<i8").tobytes()
        ).hexdigest(),
    )
    return dict(
        centers=centers,
        targets=targets,
        parents=parents,
        labels=labels,
        raw_centers=selection.raw_xy,
        info=metadata,
    )
