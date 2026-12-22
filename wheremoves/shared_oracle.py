"""Ground-truth center oracle on frozen shared-target K=8 windows."""

from __future__ import annotations

import numpy as np

from .center_metrics import pairwise_ade
from .snap_cap import Selection


def oracle_selection(data: dict, scorer, k: int = 8) -> Selection:
    targets = scorer.targets
    candidates = np.setdiff1d(np.arange(len(data["xy"])), targets, assume_unique=True)
    target_cost = (
        pairwise_ade(
            scorer.x,
            scorer.motion[candidates],
            scorer.mask,
            device=scorer.device,
            chunk_size=256,
        )
        .cpu()
        .numpy()
    )
    costs = np.concatenate((target_cost, scorer.zero_cost.cpu().numpy()), axis=1)
    static = len(candidates)
    chosen: list[int] = []
    best = np.full(len(targets), np.inf)
    for _ in range(min(k, costs.shape[1])):
        totals = np.minimum(best[:, None], costs).sum(axis=0)
        if chosen:
            totals[chosen] = np.inf
        pick = int(np.argmin(totals))
        chosen.append(pick)
        best = np.minimum(best, costs[:, pick])
    for _ in range(2):
        improved = False
        for slot in range(len(chosen)):
            others = chosen[:slot] + chosen[slot + 1 :]
            base = (
                costs[:, others].min(axis=1)
                if others
                else np.full(len(targets), np.inf)
            )
            totals = np.minimum(base[:, None], costs).sum(axis=0)
            totals[others] = np.inf
            pick = int(np.argmin(totals))
            if totals[pick] + 1e-9 < totals[chosen[slot]]:
                chosen[slot] = pick
                improved = True
        if not improved:
            break
    selected = np.array(
        [int(candidates[i]) if i < static else -1 for i in chosen], np.int64
    )
    if len(selected) < k:
        selected = np.pad(selected, (0, k - len(selected)), constant_values=-1)
    distances = np.where(selected >= 0, 0.0, np.inf)
    raw = np.zeros((k, 2), np.float64)
    raw[selected >= 0] = data["xy"][selected[selected >= 0]]
    labels = np.full(len(data["xy"]), -1, np.int64)
    labels[targets] = costs[:, chosen].argmin(axis=1)
    return Selection(raw, selected, distances, labels)
