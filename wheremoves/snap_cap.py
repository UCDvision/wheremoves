"""Evaluation-only pixel proposals and distance-capped trajectory selection."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Selection:
    raw_xy: np.ndarray
    selected: np.ndarray
    distance: np.ndarray
    labels: np.ndarray

    def capped(self, maximum):
        """Retain slots; -1 means zero displacement with no observed center."""
        accepted = (self.selected >= 0) & (self.distance <= maximum)
        return np.where(accepted, self.selected, -1), accepted


def nearest_query_pixels(xy, proposals, tree=None):
    """Global nearest query pixel, with deterministic lowest-index tie breaking."""
    xy = np.asarray(xy, dtype=np.int64)
    proposals = np.asarray(proposals, dtype=np.float64)
    if not len(xy):
        return np.full(len(proposals), -1, np.int64), np.full(len(proposals), np.inf)
    tree = cKDTree(xy) if tree is None else tree
    distances, _ = tree.query(proposals)
    selected = []
    for pixel, distance in zip(proposals, distances):
        candidates = np.asarray(
            tree.query_ball_point(pixel, float(distance) + 1e-7), np.int64
        )
        costs = np.square(xy[candidates].astype(np.float64) - pixel).sum(1)
        selected.append(int(candidates[costs == costs.min()].min()))
    return np.asarray(selected, np.int64), np.asarray(distances, np.float64)


def random_pixel_selection(xy, width, height, k, pixel_seed, labels, tree=None):
    """Uniform distinct image pixels, including pixels with no known trajectory.

    Duplicate trajectory matches are retained. Nothing is resampled after a
    failed snap, and this function never receives a GT motion/filter mask.
    Assignment labels are provided independently of the new proposal RNG.
    """
    if k > width * height:
        raise ValueError("More proposals than image pixels")
    pixels = np.random.default_rng(pixel_seed).choice(width * height, k, replace=False)
    proposals = np.stack((pixels % width, pixels // width), axis=1)
    selected, distances = nearest_query_pixels(xy, proposals, tree)
    return Selection(proposals, selected, distances, np.asarray(labels, np.int64))


def observed_center_displacements(motion, selected):
    selected = np.asarray(selected, np.int64)
    centers = np.zeros((len(selected), *motion.shape[1:]), dtype=np.float32)
    observed = selected >= 0
    centers[observed] = motion[selected[observed]]
    return centers


def target_indices(targets, selected):
    """Only accepted observed centers are excluded; failed snaps exclude none."""
    return np.setdiff1d(targets, np.unique(selected[selected >= 0]), assume_unique=True)


def foreground_metrics(gt, labels, accepted, selected):
    """A virtual static slot contributes no predicted moving foreground."""
    labels = np.asarray(labels, np.int64)
    foreground = np.zeros(len(labels), bool)
    physical = (labels >= 0) & (labels < len(accepted))
    foreground[physical] = accepted[labels[physical]]
    tp = int((foreground & gt).sum())
    fp = int((foreground & ~gt).sum())
    fn = int((~foreground & gt).sum())
    observed = selected >= 0
    return dict(
        C_in_filter=float(gt[selected[observed]].sum()) / len(selected),
        C_NN_IoU=tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        foreground_precision=tp / (tp + fp) if tp + fp else 1.0,
        foreground_recall=tp / (tp + fn) if tp + fn else 1.0,
        accepted_center_fraction=float(accepted.mean()),
        static_fallback_fraction=float((~accepted).mean()),
    )
