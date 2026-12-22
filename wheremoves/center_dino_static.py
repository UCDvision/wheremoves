"""DINO patch clusters mapped to observed centers or explicit zero motion."""

import numpy as np

from .center_selection import MODELS


def dino_static_selection(
    xy, width, height, model_name, representative_patches, patch_labels
):
    xy = np.asarray(xy, dtype=np.int64)
    representative_patches = np.asarray(representative_patches, dtype=np.int64)
    patch_labels = np.asarray(patch_labels, dtype=np.int64)
    k = len(representative_patches)
    grid = 448 // MODELS[model_name][1]
    if patch_labels.shape != (grid * grid,) or set(np.unique(patch_labels)) != set(
        range(k)
    ):
        raise ValueError("Expected K nonempty image-patch clusters")
    if len(np.unique(representative_patches)) != k or not np.array_equal(
        patch_labels[representative_patches], np.arange(k)
    ):
        raise ValueError("Expected one distinct representative patch per cluster")
    px = np.clip(((xy[:, 0] + 0.5) * grid / width).astype(int), 0, grid - 1)
    py = np.clip(((xy[:, 1] + 0.5) * grid / height).astype(int), 0, grid - 1)
    labels = patch_labels[py * grid + px]
    raw = np.rint(
        np.stack(
            (
                (representative_patches % grid + 0.5) * width / grid - 0.5,
                (representative_patches // grid + 0.5) * height / grid - 0.5,
            ),
            axis=1,
        )
    ).astype(np.int64)
    selected = np.full(k, -1, np.int64)
    centers = raw.copy()
    adjustments = []
    for cluster, target in enumerate(raw):
        members = np.flatnonzero(labels == cluster)
        if len(members):
            point = members[np.square(xy[members] - target).sum(1).argmin()]
            selected[cluster] = point
            centers[cluster] = xy[point]
            adjustments.append(float(np.linalg.norm(xy[point] - target)))
        else:
            adjustments.append(None)
    observed = selected >= 0
    if len(np.unique(selected[observed])) != int(observed.sum()):
        raise ValueError("Two feature clusters selected the same observed point")
    metadata = dict(
        raw_patch_centers=raw.tolist(),
        snap_distance_px=adjustments,
        adjusted_centers=sum(v is not None and v > 1e-4 for v in adjustments),
        static_fallback_count=int((~observed).sum()),
        static_fallback_mask=(~observed).tolist(),
        selected_point_indices=selected.tolist(),
        missing_trajectory_policy="snap to closest valid trajectory within cluster; if none, use zero displacement at every future frame",
        static_center_geometry="query image pixel retained; no ground-truth 3D position is fabricated",
    )
    return selected, centers, labels, metadata


def selected_displacements(displacements, selected):
    """Synthetic centers have exactly zero displacement; -1 is never indexed."""
    selected = np.asarray(selected, dtype=np.int64)
    output = np.zeros((len(selected), *displacements.shape[1:]), dtype=np.float32)
    valid = selected >= 0
    output[valid] = displacements[selected[valid]]
    return output
