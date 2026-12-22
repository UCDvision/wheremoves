"""Hungarian coordinate regression and class-balanced dense InfoNCE."""

import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from scipy.optimize import linear_sum_assignment


def _solve(cost):
    rows, columns = linear_sum_assignment(cost)
    return columns[np.argsort(rows)]


def matched_regression_loss(
    height_prediction,
    width_prediction,
    target_xy,
    image_height,
    image_width,
    beta=0.05,
    loss_weight=1.0,
):
    global _POOL
    if (
        height_prediction.ndim != 2
        or width_prediction.shape != height_prediction.shape
        or target_xy.shape != (*height_prediction.shape, 2)
    ):
        raise ValueError("Incompatible coordinate shapes")
    b, k = height_prediction.shape
    target = target_xy.float() / target_xy.new_tensor(
        [max(1, image_width - 1), max(1, image_height - 1)]
    )
    with torch.no_grad():
        prediction = torch.stack((width_prediction, height_prediction), dim=-1)
        costs = (
            F.smooth_l1_loss(
                prediction[:, :, None, :].expand(b, k, k, 2),
                target[:, None, :, :].expand(b, k, k, 2),
                reduction="none",
                beta=beta,
            )
            .sum(-1)
            .float()
            .cpu()
            .numpy()
        )
    if k >= 64 and b > 1:
        if _POOL is None:
            _POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="hungarian")
        columns = np.stack(list(_POOL.map(_solve, costs)))
    else:
        columns = np.stack([_solve(c) for c in costs])
    assignments = torch.from_numpy(columns).to(target_xy.device)
    matched = target.gather(1, assignments[:, :, None].expand(-1, -1, 2))
    matched_xy = target_xy.gather(1, assignments[:, :, None].expand(-1, -1, 2))
    width_loss = loss_weight * F.smooth_l1_loss(
        width_prediction, matched[..., 0], reduction="mean", beta=beta
    )
    height_loss = loss_weight * F.smooth_l1_loss(
        height_prediction, matched[..., 1], reduction="mean", beta=beta
    )
    px = (width_prediction * (image_width - 1)).round().long().clamp(0, image_width - 1)
    py = (
        (height_prediction * (image_height - 1))
        .round()
        .long()
        .clamp(0, image_height - 1)
    )
    tx, ty = matched_xy.unbind(-1)
    return dict(
        loss=height_loss + width_loss,
        height_loss=height_loss,
        width_loss=width_loss,
        pixel_l2=(
            (px.float() - tx.float()).square() + (py.float() - ty.float()).square()
        )
        .sqrt()
        .mean(),
        exact_coordinate_accuracy=((px == tx) & (py == ty)).float().mean(),
        assignments=assignments,
    )


def class_members(labels, k):
    flat = np.asarray(labels).reshape(-1)
    valid = np.flatnonzero(flat >= 0)
    values = flat[valid]
    if not len(valid) or values.max() >= k:
        raise ValueError("Invalid cluster IDs")
    counts = np.bincount(values, minlength=k)
    if not np.all(counts):
        raise ValueError("Every eligible cluster needs an anchor")
    ordered = valid[np.argsort(values, kind="stable")]
    return flat, np.split(ordered, np.cumsum(counts)[:-1])


def _small_uniform_rows(rng, rows, population, take):
    """Independent ordered uniform draws without replacement for short rows.

    Rejection resampling avoids generating `rows * population` random scores
    when each negative bank needs only a handful of members of this class.
    """
    draws = rng.integers(population, size=(rows, take), dtype=np.int32)
    for column in range(1, take):
        repeated = (draws[:, column, None] == draws[:, :column]).any(axis=1)
        while repeated.any():
            draws[repeated, column] = rng.integers(
                population, size=int(repeated.sum()), dtype=np.int32
            )
            repeated = (draws[:, column, None] == draws[:, :column]).any(axis=1)
    return draws


def negative_banks(labels, k, rng, count=1024, members=None):
    flat = np.asarray(labels).reshape(-1)
    if members is None:
        _, members = class_members(labels, k)
    if any(not len(a) for a in members):
        raise ValueError("Every eligible cluster needs an anchor")
    quota = math.ceil(count / (k - 1))
    parts = []
    classes = []
    for c, indices in enumerate(members):
        take = min(quota, len(indices))
        if take == len(indices):
            chosen = np.broadcast_to(indices, (k, take))
        elif take <= 384 and len(indices) >= 4 * take:
            chosen = indices[_small_uniform_rows(rng, k, len(indices), take)]
        else:
            scores = rng.random((k, len(indices)), dtype=np.float32)
            chosen = indices[np.argpartition(scores, take - 1, axis=1)[:, :take]]
        parts.append(chosen)
        classes.extend([c] * take)
    pool = np.concatenate(parts, axis=1)
    classes = np.asarray(classes)
    banks = np.full((k, count), -1, dtype=np.int32)
    for c in range(k):
        selected = pool[c, classes != c]
        if len(selected) > count:
            selected = rng.choice(selected, count, replace=False)
        elif len(selected) < count:
            allowed = (flat >= 0) & (flat != c)
            allowed[selected] = False
            remaining = np.flatnonzero(allowed)
            if len(remaining):
                selected = np.concatenate(
                    (
                        selected,
                        rng.choice(
                            remaining,
                            min(count - len(selected), len(remaining)),
                            replace=False,
                        ),
                    )
                )
        banks[c, : len(selected)] = selected
    return banks


def anchor_blocks(labels, k, block_size=128, members=None):
    indices = []
    weights = []
    classes = []
    if members is None:
        _, members = class_members(labels, k)
    if block_size is None:
        counts = np.asarray([len(m) for m in members])
        # Trade padded anchor arithmetic against per-block bank gathering.
        # This only removes zero-weight padding; all real anchors are kept.
        block_size = min(
            (8, 16, 32, 64, 128),
            key=lambda b: int(((counts + b - 1) // b).sum()) * (b + 8),
        )
    for c in range(k):
        group = members[c]
        for start in range(0, len(group), block_size):
            part = group[start : start + block_size]
            row = np.zeros(block_size, np.int64)
            row[: len(part)] = part
            weight = np.zeros(block_size, np.float32)
            weight[: len(part)] = 1 / (k * len(group))
            indices.append(row)
            weights.append(weight)
            classes.append(c)
    return np.stack(indices), np.stack(weights), np.asarray(classes, np.int64)


def _packed_block_loss(pixels, points, banks, indices, weights, classes, temperature):
    k = points.shape[1]
    anchors = pixels[indices]
    negative_ids = banks[classes]
    negatives = pixels[negative_ids.clamp_min(0)]
    point_logits = (
        torch.bmm(anchors, points[classes // k].transpose(1, 2)) / temperature
    )
    pixel_logits = torch.bmm(anchors, negatives.transpose(1, 2)) / temperature
    pixel_logits = pixel_logits.masked_fill(negative_ids[:, None, :] < 0, -torch.inf)
    logits = torch.cat((point_logits, pixel_logits), dim=-1).float()
    targets = (classes % k)[:, None].expand_as(weights)
    ce = F.cross_entropy(
        logits.flatten(0, 1), targets.reshape(-1), reduction="none"
    ).reshape_as(weights)
    return (ce * weights).sum()


def pack_plans(plans, num_pixels, k):
    """Pack on the CPU; one bank transfer and a handful of block transfers."""
    banks = []
    groups = defaultdict(lambda: [[], [], []])
    for b, (bank, indices, weights, classes) in enumerate(plans):
        banks.append(torch.where(bank >= 0, bank + b * num_pixels, bank))
        group = groups[indices.shape[1]]
        group[0].append(indices + b * num_pixels)
        group[1].append(weights / len(plans))
        group[2].append(classes + b * k)
    return torch.cat(banks), [
        tuple(torch.cat(values) for values in groups[width]) for width in sorted(groups)
    ]


def dense_loss_packed(
    pixel_embeddings,
    point_embeddings,
    assignments,
    plans,
    temperature=0.07,
    packed_plan=None,
):
    pixels = (
        F.normalize(pixel_embeddings.float(), dim=-1)
        .to(pixel_embeddings.dtype)
        .flatten(0, 2)
    )
    points = F.normalize(point_embeddings.float(), dim=-1).to(point_embeddings.dtype)
    points = points.gather(1, assignments.argsort(1)[:, :, None].expand_as(points))
    bank, groups = (
        packed_plan
        if packed_plan is not None
        else pack_plans(
            plans,
            pixel_embeddings.shape[1] * pixel_embeddings.shape[2],
            points.shape[1],
        )
    )
    bank = bank.to(pixels.device, non_blocking=True)
    block_function = _packed_block_loss
    total = pixels.sum() * 0
    for indices, weights, classes in groups:
        indices = indices.to(pixels.device, non_blocking=True)
        weights = weights.to(pixels.device, non_blocking=True)
        classes = classes.to(pixels.device, non_blocking=True)
        # Approximately 4096 anchors/chunk; cap gathered bank memory too.
        chunk = min(256, max(16, 4096 // indices.shape[1]))
        for start in range(0, len(classes), chunk):
            args = (
                pixels,
                points,
                bank,
                indices[start : start + chunk],
                weights[start : start + chunk],
                classes[start : start + chunk],
                temperature,
            )
            total = total + (
                checkpoint(
                    block_function, *args, use_reentrant=False, preserve_rng_state=False
                )
                if torch.is_grad_enabled()
                else block_function(*args)
            )
    return total


def fast_filtered_plan(labels, k, rng, cap=1024, negative_count=1024):
    """Vectorized class-stratified negatives; unknown/padded pixels never enter."""
    mapped = np.asarray(labels).copy()
    if np.any((mapped < -2) | (mapped >= k)):
        raise ValueError("Invalid stored cluster labels")
    mapped[mapped == -1] = k
    present = k + int(np.any(mapped == k))
    _, members = class_members(mapped, present)
    banks = negative_banks(mapped, present, rng, count=negative_count, members=members)
    if present == k:
        banks = np.concatenate((banks, np.full((1, negative_count), -1, np.int32)))
    anchors = members.copy()
    if present > k and len(anchors[k]) > cap:
        anchors[k] = rng.choice(anchors[k], cap, replace=False)
    indices, weights, classes = anchor_blocks(mapped, present, None, anchors)
    return banks, indices, weights, classes
