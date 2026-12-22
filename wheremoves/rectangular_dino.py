"""Aspect-preserving CMU inputs and rectangular DINO patch coordinates."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .center_selection import MODELS, feature_clusters
from .snap_cap import Selection


def padded_size(width, height, patch_size):
    return width + (-width) % patch_size, height + (-height) % patch_size


@dataclass
class PatchFeatures:
    values: torch.Tensor
    width: int
    height: int
    patch_size: int

    @property
    def grid(self):
        width, height = padded_size(self.width, self.height, self.patch_size)
        return height // self.patch_size, width // self.patch_size


def load_models(device, width=480, height=270):
    import timm

    models = {}
    for name, (identifier, patch) in MODELS.items():
        padded_w, padded_h = padded_size(width, height, patch)
        models[name] = (
            timm.create_model(
                identifier, pretrained=True, img_size=(padded_h, padded_w)
            )
            .eval()
            .to(device)
        )
    return models


@torch.inference_mode()
def extract_features(models, rgb, device):
    """Normalize the common RGB once; pad, never resize, for each patch size."""
    height, width = rgb.shape[:2]
    image = torch.as_tensor(np.array(rgb, copy=True), device=device)
    image = image.permute(2, 0, 1)[None].float() / 255
    mean = image.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = image.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    image = (image - mean) / std
    result = {}
    for name, model in models.items():
        patch = MODELS[name][1]
        padded_w, padded_h = padded_size(width, height, patch)
        canvas = F.pad(image, (0, padded_w - width, 0, padded_h - height))
        tokens = model.forward_features(canvas)
        values = F.normalize(tokens[0, model.num_prefix_tokens :].float(), dim=-1)
        if len(values) != (padded_h // patch) * (padded_w // patch):
            raise ValueError("DINO output does not match its rectangular patch grid")
        result[name] = PatchFeatures(values, width, height, patch)
    return result


def map_patch_clusters(xy, features, representatives, patch_labels):
    """Use actual patch extents, including the real portion of edge patches."""
    xy = np.asarray(xy, np.int64)
    representatives = np.asarray(representatives, np.int64)
    patch_labels = np.asarray(patch_labels, np.int64)
    gh, gw = features.grid
    patch = features.patch_size
    if patch_labels.shape != (gh * gw,):
        raise ValueError("Patch-label count differs from the rectangular grid")
    if np.any(xy < 0) or np.any(xy >= [features.width, features.height]):
        raise ValueError("A query point lies outside the unpadded image")
    labels = patch_labels[(xy[:, 1] // patch) * gw + xy[:, 0] // patch]
    left = representatives % gw * patch
    top = representatives // gw * patch
    right = np.minimum(left + patch, features.width)
    bottom = np.minimum(top + patch, features.height)
    if np.any(right <= left) or np.any(bottom <= top):
        raise ValueError("A representative patch contains padding only")
    raw = np.rint(
        np.stack(((left + right - 1) / 2, (top + bottom - 1) / 2), axis=1)
    ).astype(np.int64)
    selected = np.full(len(representatives), -1, np.int64)
    distances = np.full(len(representatives), np.inf)
    for cluster, target in enumerate(raw):
        members = np.flatnonzero(labels == cluster)
        if len(members):
            squared = np.square(xy[members] - target).sum(1)
            selected[cluster] = members[squared.argmin()]
            distances[cluster] = np.sqrt(squared.min())
    return Selection(raw.astype(np.float64), selected, distances, labels)


def select(features, xy, k, seed):
    representatives, labels, _ = feature_clusters(features.values, k, seed)
    return map_patch_clusters(xy, features, representatives, labels)
