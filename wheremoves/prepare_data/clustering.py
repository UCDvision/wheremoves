"""Motion filtering, sampled k-medoids, and dense selector targets."""

import hashlib

import numpy as np
import torch

from ..libero_oracle import alternate_kmedoids_torch, spatial_fps

KS = (4, 8, 16, 32, 64, 128, 256)


def seed_for(*values):
    key = "/".join(map(str, values)).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")


def distances(a, b):
    """Average Euclidean displacement distance over the window."""
    result = a.new_empty((len(a), len(b)))
    # Bound the temporary [batch, reference, time, coordinates] allocation.
    chunk = max(1, min(512, 8_000_000 // (len(b) * b.shape[1] * b.shape[2])))
    for start in range(0, len(a), chunk):
        stop = start + chunk
        result[start:stop] = torch.linalg.vector_norm(
            a[start:stop, None] - b[None], dim=-1
        ).mean(dim=-1)
    return result


def medoids_for(descriptors, pixels, k, rng, sample_size, repeats, device):
    tracks = torch.tensor(descriptors, dtype=torch.float32, device=device)
    count = len(tracks)
    sample_size = min(count, max(sample_size, 2 * k))
    weights = np.ones(sample_size, dtype=np.float32)
    proposals = [spatial_fps(pixels, k)]
    for _ in range(repeats):
        selected = rng.choice(count, sample_size, replace=False)
        sample = tracks[selected]
        medoids = alternate_kmedoids_torch(distances(sample, sample), k, weights)
        proposals.append(selected[medoids])
    best_cost = float("inf")
    best = None
    for medoids in proposals:
        nearest, labels = distances(tracks, tracks[medoids]).min(dim=1)
        labels = labels.cpu().numpy()
        cost = float(nearest.mean())
        if cost < best_cost and len(np.unique(labels)) == k:
            best_cost = cost
            best = medoids, labels
    return best


def distinct_representatives(labels, medoids, motion, pixels):
    """Find a unique raster pixel for each cluster, closest to its track medoid."""
    if len(np.unique(pixels[medoids])) == len(medoids):
        return medoids
    choices = []
    for cluster, medoid in enumerate(medoids):
        members = np.flatnonzero(labels == cluster)
        errors = np.linalg.norm(motion[members] - motion[medoid], axis=-1).mean(axis=1)
        ordered = members[np.argsort(errors, kind="stable")]
        choices.append(list(dict.fromkeys(int(pixels[member]) for member in ordered)))
    owners, chosen = {}, {}

    def assign(cluster, seen):
        for pixel in choices[cluster]:
            if pixel in seen:
                continue
            seen.add(pixel)
            if pixel not in owners or assign(owners[pixel], seen):
                owners[pixel], chosen[cluster] = cluster, pixel
                return True
        return False

    if not all(
        assign(cluster, set())
        for cluster in sorted(range(len(medoids)), key=lambda i: len(choices[i]))
    ):
        return None
    return np.array(
        [
            np.flatnonzero((labels == cluster) & (pixels == chosen[cluster]))[0]
            for cluster in range(len(medoids))
        ]
    )


def labels_for(window, source, ks, device, sample_size, repeats, seed):
    h, w = window.rgb.shape[:2]
    xy, tracks = np.asarray(window.xy), np.asarray(window.tracks, dtype=np.float32)
    if (
        tracks.ndim != 3
        or tracks.shape[1] < 2
        or tracks.shape[2] != (2 if source == "im2flow2act" else 3)
        or xy.shape != (len(tracks), 2)
    ):
        raise ValueError(
            f"Invalid source tracks in {window.source_id}, frame {window.frame}"
        )
    if window.rgb.shape != (h, w, 3) or window.rgb.dtype != np.uint8:
        raise ValueError("Query RGB must be an H×W×3 uint8 array")
    inside = np.isfinite(xy).all(1) & (xy >= 0).all(1) & (xy < [w, h]).all(1)
    indices = np.flatnonzero(inside)
    rounded = np.minimum(np.floor(xy[indices] + 0.5), [w - 1, h - 1]).astype(np.int32)
    flat = rounded[:, 1] * w + rounded[:, 0]
    trajectories = tracks[indices]
    finite = np.isfinite(trajectories).all(axis=(1, 2))
    delta = trajectories - trajectories[:, :1]
    if window.candidates is not None:
        moving = np.asarray(window.candidates, dtype=bool)[indices]
    elif source == "robocasa":
        moving = np.linalg.norm(delta[:, -1], axis=-1) > 0.001
    elif source == "im2flow2act":
        raise ValueError(
            "Im2Flow2Act windows must provide the task-specific candidate mask"
        )
    else:
        moving = np.linalg.norm(delta, axis=-1).max(axis=1) > 0.001
    candidates = np.flatnonzero(moving & finite)
    motion, pixels = delta[candidates], flat[candidates]

    # For colliding tracks, prefer the query coordinate closest to the pixel center.
    residual = np.square(xy[indices] - rounded).sum(1)
    order = np.lexsort((indices, residual, flat))
    _, first = np.unique(flat[order], return_index=True)
    owner = order[first]
    track_labels = np.full(len(indices), -2, dtype=np.int16)
    track_labels[finite] = -1
    result = {}
    for k in ks:
        if len(candidates) < k or len(np.unique(pixels)) < k:
            continue
        rng = np.random.default_rng(
            seed_for(seed, source, window.source_id, window.frame, window.camera, k)
        )
        clustered = medoids_for(
            motion, rounded[candidates], k, rng, sample_size, repeats, device
        )
        if clustered is None:
            continue
        medoids, labels = clustered
        selected = distinct_representatives(labels, medoids, motion, pixels)
        if selected is None:
            continue
        track_labels[candidates] = labels
        target = np.full(h * w, -2, dtype=np.int16)
        target[flat[owner]] = track_labels[owner]
        target[pixels[selected]] = np.arange(k)
        result[f"assignment_{k}"] = target.reshape(h, w)
        result[f"medoid_xy_{k}"] = rounded[candidates[selected]].astype(np.uint16)
    return result
