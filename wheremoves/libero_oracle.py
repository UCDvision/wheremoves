"""CLARA displacement medoids for the LIBERO trajectory benchmark."""

import numpy as np

from .snap_cap import Selection


def pairwise_track_distances_torch(
    a: np.ndarray,
    b: np.ndarray,
    *,
    device: str,
    chunk_size: int,
):
    """Torch distance matrix retained on-device for GPU CLARA refinement."""
    import torch

    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.ndim != 3 or b.ndim != 3 or a.shape[1:] != b.shape[1:]:
        raise ValueError(f"incompatible descriptor shapes: {a.shape} and {b.shape}")
    b_tensor = torch.as_tensor(b, dtype=torch.float32, device=device)
    outputs = []
    with torch.no_grad():
        for start in range(0, len(a), chunk_size):
            a_tensor = torch.as_tensor(
                a[start : start + chunk_size], dtype=torch.float32, device=device
            )
            outputs.append(
                torch.linalg.vector_norm(
                    a_tensor[:, None] - b_tensor[None], dim=-1
                ).mean(dim=-1)
            )
    return torch.cat(outputs, dim=0)


def alternate_kmedoids_torch(
    distance,
    k: int,
    weights: np.ndarray,
    *,
    max_iterations: int = 30,
) -> np.ndarray:
    """CUDA implementation of the weighted alternate K-medoids update."""
    import torch

    count = len(distance)
    if k >= count:
        return np.arange(count, dtype=np.int64)
    device = distance.device
    weight = torch.as_tensor(weights, dtype=torch.float32, device=device)
    normalized = weight / weight.sum()
    with torch.no_grad():
        medoids = [int(torch.argmin(normalized @ distance).item())]
        nearest = distance[:, medoids[0]].clone()
        for _ in range(1, k):
            costs = normalized @ torch.minimum(nearest[:, None], distance)
            costs[torch.as_tensor(medoids, device=device)] = torch.inf
            index = int(torch.argmin(costs).item())
            medoids.append(index)
            nearest = torch.minimum(nearest, distance[:, index])
        result = torch.as_tensor(medoids, dtype=torch.long, device=device)
        cluster_ids = torch.arange(k, device=device)[:, None]
        for _ in range(max_iterations):
            assignments = torch.argmin(distance[:, result], dim=1)
            weighted_distance = weight[:, None] * distance
            cost_sums = torch.zeros((k, count), dtype=distance.dtype, device=device)
            cost_sums.index_add_(0, assignments, weighted_distance)
            denominators = torch.zeros(k, dtype=distance.dtype, device=device)
            denominators.index_add_(0, assignments, weight)
            costs = (
                cost_sums
                / denominators.clamp_min(torch.finfo(distance.dtype).tiny)[:, None]
            )
            member_mask = assignments[None, :] == cluster_ids
            costs.masked_fill_(~member_mask, torch.inf)
            updated = torch.argmin(costs, dim=1)
            empty = denominators == 0
            updated[empty] = result[empty]
            if torch.equal(updated, result):
                break
            result = updated
    return result.cpu().numpy()


def spatial_fps(pixel_uv: np.ndarray, k: int) -> np.ndarray:
    """A deterministic feasible K-set used as a lower-risk CLARA baseline."""
    xy = np.asarray(pixel_uv, dtype=np.float32)
    first = int(np.argmin(np.linalg.norm(xy - xy.mean(axis=0), axis=1)))
    selected = [first]
    nearest = np.linalg.norm(xy - xy[first], axis=1)
    nearest[first] = -np.inf
    while len(selected) < min(k, len(xy)):
        index = int(np.argmax(nearest))
        selected.append(index)
        nearest = np.minimum(nearest, np.linalg.norm(xy - xy[index], axis=1))
        nearest[np.asarray(selected)] = -np.inf
    return np.asarray(selected, dtype=np.int64)


def select(xy, scorer, k, seed):
    targets = scorer.targets
    tracks = scorer.motion[targets]
    num_points = len(targets)
    weights = np.ones(num_points, dtype=np.float32)
    probabilities = np.full(num_points, 1.0 / num_points)
    rng = np.random.default_rng(seed)
    candidates = [spatial_fps(xy[targets], k)]
    for _ in range(2):
        sample = rng.choice(
            num_points, min(num_points, max(512, 2 * k)), replace=False, p=probabilities
        )
        distances = pairwise_track_distances_torch(
            tracks[sample], tracks[sample], device=scorer.device, chunk_size=128
        )
        candidates.append(
            sample[alternate_kmedoids_torch(distances, k, weights[sample])]
        )

    best_cost = np.inf
    for medoids in candidates:
        distances = (
            pairwise_track_distances_torch(
                tracks, tracks[medoids], device=scorer.device, chunk_size=1024
            )
            .cpu()
            .numpy()
        )
        labels = distances.argmin(axis=1)
        cost = distances[np.arange(num_points), labels].mean(dtype=np.float64)
        if cost < best_cost:
            best_cost = cost
            best_medoids = medoids
            best_labels = labels
    selected = targets[best_medoids]
    dense = np.full(len(xy), -1, dtype=np.int64)
    dense[targets] = best_labels
    return Selection(xy[selected], selected, np.zeros(k), dense)
