"""Metrics for transferring a selected pixel's displacement to another pixel.

Tracks are [point, time, coordinate], including the query at time zero. The
target's ground-truth visibility defines support; center visibility must never
remove difficult target frames. All reported errors exclude the query frame.
"""

from __future__ import annotations

import numpy as np

PWT_3D = (0.01, 0.02, 0.05, 0.10, 0.20)
PWT_2D = (1.0, 2.0, 4.0, 8.0, 16.0)


def displacement_tracks(tracks: np.ndarray) -> np.ndarray:
    tracks = np.asarray(tracks, dtype=np.float32)
    if tracks.ndim != 3 or tracks.shape[1] < 2 or tracks.shape[2] not in (2, 3):
        raise ValueError("Expected [N,T,D], T>=2, D in {2,3}")
    if not np.isfinite(tracks).all():
        raise ValueError(
            "Center/target trajectories must be finite on the full horizon"
        )
    return np.ascontiguousarray(tracks[:, 1:] - tracks[:, :1])


def pairwise_ade(
    displacements, centers, visibility, *, device="cpu", squared=False, chunk_size=256
):
    """Target-masked ADE matrix, including asymmetric visibility support."""
    import torch

    x = torch.as_tensor(displacements, dtype=torch.float32, device=device)
    c = torch.as_tensor(centers, dtype=torch.float32, device=device)
    mask = torch.as_tensor(visibility, dtype=torch.bool, device=device)
    if mask.shape != x.shape[:2] or c.shape[1:] != x.shape[1:]:
        raise ValueError("Incompatible tracks or visibility")
    result = []
    with torch.inference_mode():
        for start in range(0, len(x), chunk_size):
            delta = x[start : start + chunk_size, None] - c[None]
            error = delta.square().sum(-1)
            if not squared:
                error = error.sqrt()
            support = mask[start : start + chunk_size]
            count = support.sum(-1)
            cost = (error * support[:, None]).sum(-1) / count[:, None].clamp_min(1)
            cost[count == 0] = torch.inf
            result.append(cost)
    return torch.cat(result)


def score_assignment(
    displacements, centers, labels, visibility, thresholds, *, squared=False
):
    """Return sufficient statistics and metrics; one label drives every metric."""
    x = np.asarray(displacements, dtype=np.float32)
    c = np.asarray(centers, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    mask = np.asarray(visibility, dtype=bool)
    if mask.shape != x.shape[:2] or labels.shape != (len(x),):
        raise ValueError("Incompatible labels or visibility")
    if np.any(labels < 0) or np.any(labels >= len(c)):
        raise ValueError("Invalid center label")
    errors = np.linalg.norm(x - c[labels], axis=-1).astype(np.float64)
    scored = errors[mask]
    final = errors[:, -1][mask[:, -1]]
    n, nf = len(scored), len(final)
    counts = [int(np.count_nonzero(scored < threshold)) for threshold in thresholds]
    sums = {
        "error_sum": float(scored.sum()),
        "squared_error_sum": float(np.square(scored).sum()),
        "final_error_sum": float(final.sum()),
        "final_squared_error_sum": float(np.square(final).sum()),
        "frame_point_count": n,
        "final_point_count": nf,
        "target_point_count": len(x),
        "pwt_counts": counts,
    }
    sums.update(
        ADE=(sums["squared_error_sum" if squared else "error_sum"] / n if n else None),
        FDE=(
            sums["final_squared_error_sum" if squared else "final_error_sum"] / nf
            if nf
            else None
        ),
        PWT=(float(np.mean(counts)) / n if n else None),
        ADE_l2=(sums["error_sum"] / n if n else None),
        FDE_l2=(sums["final_error_sum"] / nf if nf else None),
        ADE_squared=(sums["squared_error_sum"] / n if n else None),
        FDE_squared=(sums["final_squared_error_sum"] / nf if nf else None),
    )
    return sums


def compare_assignments(
    displacements,
    centers,
    assigned,
    visibility,
    thresholds,
    *,
    device="cpu",
    squared=False,
    chunk_size=256,
):
    """Independently recompute C, then compare it with the supplied C+NN labels."""
    cost = pairwise_ade(
        displacements,
        centers,
        visibility,
        device=device,
        squared=squared,
        chunk_size=chunk_size,
    )
    best = cost.argmin(1).cpu().numpy()
    assigned = np.asarray(assigned, dtype=np.int64)
    supported = np.asarray(visibility).any(1)
    values = cost.cpu().numpy()
    indices = np.arange(len(best))[supported]
    regret = values[indices, assigned[supported]] - values[indices, best[supported]]
    return {
        "C": score_assignment(
            displacements, centers, best, visibility, thresholds, squared=squared
        ),
        "C+NN": score_assignment(
            displacements, centers, assigned, visibility, thresholds, squared=squared
        ),
        "assignment_disagreements": int(
            np.count_nonzero((best != assigned) & supported)
        ),
        "strictly_suboptimal_assignments": int(np.count_nonzero(regret > 1e-7)),
        "max_ade_regret": float(regret.max(initial=0)),
    }
