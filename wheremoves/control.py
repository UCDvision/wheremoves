"""Run one RoboCasa replan with WhereMoves, the trajectory WAM, and the action policy."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

from .data import MODEL_REPO, artifact
from .selector import load_selector
from .trajectory_wam import TrajectoryWAM

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
PROPRIO = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
POLICY_POINTS = 256


def load_robocasa_model(
    component, device, *, model_root=None, revision=None, checkpoint=None
):
    from safetensors.torch import load_file

    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config, weights = saved["config"], saved["ema"]
    else:
        prefix = f"robocasa/{component}"
        file = artifact(
            MODEL_REPO, f"{prefix}/config.json", root=model_root, revision=revision
        )
        config = json.loads(file.read_text(encoding="utf-8"))
        file = artifact(
            MODEL_REPO,
            f"{prefix}/model.safetensors",
            root=model_root,
            revision=revision,
        )
        weights = load_file(str(file))
    architecture = config["architecture"]
    if component == "trajectory-wam":
        keys = (
            "dim",
            "depth",
            "heads",
            "image_model",
            "qk_rms_limit",
            "scene_context_points",
            "scene_patch_size",
        )
        model = TrajectoryWAM(**{key: architecture[key] for key in keys})
    elif component == "policy":
        from .action_policy import PerViewSubgoalPolicy

        model = PerViewSubgoalPolicy(
            config["observations"], vision_pretrained=False, **architecture
        )
    else:
        raise ValueError(f"Unknown RoboCasa component {component!r}")
    for alias, source in config.get("tensor_aliases", {}).items():
        weights[alias] = weights[source]
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval().requires_grad_(False)


def fill_motion_groups(labels, scores, centers, total=POLICY_POINTS):
    """Allocate policy slots across motion groups and rank by cosine similarity."""
    k = len(centers)
    sizes = np.bincount(labels[labels >= 0], minlength=k)
    order = np.lexsort((np.arange(k), -sizes))
    is_center = np.zeros(len(labels), dtype=bool)
    is_center[centers] = True
    members = [np.flatnonzero((labels == group) & ~is_center) for group in range(k)]
    capacity = np.asarray([len(member) for member in members])
    count, remainder = divmod(total - k, k)
    requested = np.full(k, count)
    requested[order[:remainder]] += 1
    allocated = np.minimum(requested, capacity)
    deficit = total - k - allocated.sum()
    while deficit:
        available = order[allocated[order] < capacity[order]]
        if not len(available):
            break
        update = available[:deficit]
        allocated[update] += 1
        deficit -= len(update)
    if deficit:
        repeat_order = order[capacity[order] > 0]
        if not len(repeat_order):
            repeat_order = order
        np.add.at(allocated, np.resize(repeat_order, deficit), 1)

    target_indices = []
    parent_indices = []
    for group, center in enumerate(centers):
        pool = members[group]
        ranked = (
            pool[np.argsort(-scores[pool], kind="stable")] if len(pool) else [center]
        )
        target_indices.extend([center, *np.resize(ranked, allocated[group])])
        parent_indices.extend([group] * (allocated[group] + 1))
    return np.asarray(target_indices), np.asarray(parent_indices)


def select_queries(selector, images, valid, k, device, selector_text=None):
    rgb = torch.as_tensor(images[-1], device=device).permute(0, 3, 1, 2).float() / 255
    mean = rgb.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = rgb.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    autocast = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )
    text_args = ()
    if selector_text is not None:
        tokens, valid_tokens = selector_text
        text_args = (
            torch.as_tensor(tokens, device=device)[None].expand(3, -1, -1),
            torch.as_tensor(valid_tokens, device=device)[None].expand(3, -1),
        )
    with autocast:
        y, x, dense, embeddings = selector((rgb - mean) / std, k, *text_args)
    proposals = torch.stack((x * 127, y * 127), -1).float().cpu().numpy()
    source_pixels, target_pixels, parents = [], [], []
    for camera in range(3):
        v, u = np.nonzero(valid[camera])
        points = np.column_stack((u, v))
        if not len(points):
            raise ValueError(f"{CAMERAS[camera]} has no valid depth pixels")
        centers = cKDTree(points).query(proposals[camera])[1]
        normalized = F.normalize(dense[camera, v, u].float(), dim=-1)
        group_features = F.normalize(embeddings[camera].float(), dim=-1)
        logits = (normalized @ group_features.T).cpu().numpy()
        labels = logits.argmax(axis=1)
        scores = logits[np.arange(len(points)), labels]
        labels[labels == k] = -1
        children, group = fill_motion_groups(labels, scores, centers)
        source_pixels.append(points[centers])
        target_pixels.append(points[children])
        parents.append(group + camera * k)
    return np.stack(source_pixels), np.stack(target_pixels), np.concatenate(parents)


def points_at(xyz, pixels):
    return xyz[np.arange(3)[:, None], pixels[:, :, 1], pixels[:, :, 0]].reshape(-1, 3)


def make_batch(observation, query_pixels, device):
    eef = observation["proprio"][-1, :3]
    rotation = observation["base_rotation"]
    xyz = observation["xyz"]
    valid = observation["valid"]
    initial = (points_at(xyz, query_pixels) - eef) @ rotation / 0.25
    scene = np.where(valid[..., None], (xyz - eef) @ rotation / 0.25, 0).astype(
        np.float32
    )
    count = query_pixels.shape[1]
    tensors = dict(
        images=observation["images"].transpose(0, 1, 4, 2, 3),
        proprio=observation["proprio"],
        initial=initial.astype(np.float32),
        uv=(query_pixels.reshape(-1, 2).astype(np.float32) / 127) * 2 - 1,
        camera=np.repeat(np.arange(3), count),
        valid=np.ones(3 * count, dtype=bool),
        base_rotation=rotation,
        scene_dense_xyz=scene,
        scene_dense_valid=valid,
        text=observation["text"],
        text_valid=observation["text_valid"],
    )
    return {
        name: torch.as_tensor(value, device=device)[None]
        for name, value in tensors.items()
    }


@torch.inference_mode()
def replan(observation, selector, wam, *, k, device, policy=None, language=False):
    """Run a replan for two causal RGB/proprio frames and current calibrated geometry."""
    if not 1 <= k <= POLICY_POINTS:
        raise ValueError("K must be between 1 and 256 per camera")
    device = torch.device(device)
    shapes = {
        "images": (2, 3, 128, 128, 3),
        "xyz": (3, 128, 128, 3),
        "valid": (3, 128, 128),
        "proprio": (2, 9),
        "base_rotation": (3, 3),
        "text": (77, 512),
        "text_valid": (77,),
    }
    for name, shape in shapes.items():
        if observation[name].shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
    if (
        observation["valid"].dtype != np.bool_
        or observation["text_valid"].dtype != np.bool_
    ):
        raise ValueError("valid and text_valid must be boolean arrays")
    selector_text = None
    if language:
        selector_text = (
            observation["selector_text"],
            observation["selector_text_valid"],
        )
    queries, targets, parents = select_queries(
        selector, observation["images"], observation["valid"], k, device, selector_text
    )
    batch = make_batch(observation, queries, device)
    displacement = wam(batch)[0].float().cpu().numpy()
    displacement = displacement[parents]
    xyz = points_at(observation["xyz"], targets)
    eef = observation["proprio"][-1, :3]
    rotation = observation["base_rotation"]
    tracks = xyz[:, None] + (displacement * 0.05) @ rotation.T
    subgoals = np.concatenate(
        ((((xyz - eef) @ rotation) / 0.25)[:, None], displacement), axis=1
    )
    output = dict(
        queries=queries, policy_pixels=targets, tracks=tracks, subgoals=subgoals
    )
    if policy is not None:
        output.update(
            predict_actions(
                observation, subgoals, np.ones(len(xyz), dtype=bool), policy, device
            )
        )
    return output


def predict_actions(observation, subgoals, valid, policy, device):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    obs = {
        camera + "_image": observation["images"][:, index]
        for index, camera in enumerate(CAMERAS)
    }
    obs.update(zip(PROPRIO, np.split(observation["proprio"], (3, 7), axis=1)))
    batch = {
        "obs": {
            key: torch.as_tensor(value, device=device)[None]
            for key, value in obs.items()
        },
        "track_valid": torch.as_tensor(valid, dtype=torch.bool, device=device)[None],
        "subgoals": torch.as_tensor(subgoals, device=device)[None],
    }
    with sdpa_kernel(SDPBackend.MATH):
        result = policy.predict_action(batch)
    return {key: value[0].cpu().numpy() for key, value in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "observation", type=Path, help="NPZ matching the schema in paper/README.md"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model-root", type=Path, help="Local mirror of the Hugging Face models"
    )
    parser.add_argument("--model-revision")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--language", action="store_true")
    parser.add_argument(
        "--actions", action="store_true", help="Also run the action diffusion policy"
    )
    parser.add_argument("--seed", type=int, default=125)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    options = dict(model_root=args.model_root, revision=args.model_revision)
    weights_path = (
        "language/model.safetensors" if args.language else "standard/model.safetensors"
    )
    weights = artifact(
        MODEL_REPO, weights_path, root=args.model_root, revision=args.model_revision
    )
    selector = load_selector(weights, args.device, language=args.language)
    wam = load_robocasa_model("trajectory-wam", args.device, **options)
    policy = (
        load_robocasa_model("policy", args.device, **options) if args.actions else None
    )
    with np.load(args.observation, allow_pickle=False) as observation:
        output = replan(
            dict(observation),
            selector,
            wam,
            k=args.k,
            device=args.device,
            policy=policy,
            language=args.language,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        np.savez_compressed(stream, **output)
    print(f"Wrote {len(output['tracks'])} future tracks to {args.output}")


if __name__ == "__main__":
    main()
