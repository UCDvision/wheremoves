"""Generate trajectories and evaluate the Im2Flow2Act policy for Table 5."""

import argparse
import csv
import inspect
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment

TASKS = ("pickNplace", "pouring", "drawer_open", "folding")
METHODS = ("ours", "ours_language", "random", "grid", "dinov2", "dinov3", "native")


def native_grid(boxes, height, width):
    boxes = np.asarray(boxes).reshape(-1, 4)
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    if np.any(areas <= 0):
        raise ValueError("Bounding boxes must have positive area")
    sides = np.sqrt(np.round(areas / areas.sum() * 1024)).astype(int)
    points = []
    for box, count in zip(boxes, sides):
        x0, y0, x1, y1 = box / np.array([width, height, width, height]) * 224
        x, y = np.meshgrid(np.linspace(x0, x1, count), np.linspace(y0, y1, count))
        points.append(np.column_stack((x.ravel(), y.ravel())))
    points = np.concatenate(points).clip(0, 223).astype(np.int64)
    if not 1 <= len(points) <= 1024:
        raise ValueError("Invalid native AnimateFlow grid size")
    return np.concatenate((points, np.repeat(points[:1], 1024 - len(points), axis=0)))


def replace_queries(selected, native):
    if native.shape != (1024, 2) or selected.shape not in ((8, 2), (128, 2)):
        raise ValueError("Expected a native 1024 grid and K=8 or K=128 selected pixels")
    raw = np.clip(selected / 256 * 224, 0, 223).astype(np.int64)
    rows, slots = linear_sum_assignment(np.square(raw[:, None] - native[None]).sum(-1))
    query = native.copy()
    query[slots] = raw[rows]
    return query, slots[np.argsort(rows)]


def policy_plan(flows, centers, slots, children, parents):
    if flows.shape != (1024, 32, 3) or not np.isfinite(flows).all():
        raise ValueError(
            "Expected finite AnimateFlow trajectories with shape (1024,32,3)"
        )
    retained = flows[slots].transpose(1, 0, 2).astype(np.float32).copy()
    retained[..., 2][retained[..., 2] > 0.99] = 1
    retained = retained.clip(0, 1)
    result = retained[:, parents].copy()
    result[..., :2] += (children - centers[parents])[None] / 256
    return result


def choose(method, rgb, pixels, k, model, dino, device, caption):
    import torch
    import torch.nn.functional as F
    from scipy.spatial import cKDTree

    from .control import fill_motion_groups
    from .evaluate import rgb_selection
    from .robocasa import baselines
    from .recorded_observation import encode_instruction
    from .selector import model_image
    from .center_selection import stable_seed

    if method in ("ours", "ours_language"):
        image, top = model_image(rgb, "im2flow2act", device)
        tree = cKDTree(pixels)
        if method == "ours_language":
            tokens, valid = encode_instruction(caption, device=device)
            original = model

            def model(tensor, budget):
                return original(
                    tensor,
                    budget,
                    torch.as_tensor(tokens, device=device)[None],
                    torch.as_tensor(valid, device=device)[None],
                )

            model.pixel_coordinates = original.pixel_coordinates
        selection = rgb_selection(model, image, top, pixels, tree, 256, 256, k, device)
        # Rank auxiliary pixels by their similarity to the assigned representation.
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            _, _, dense, embeddings = model(image, k)
        embeddings = F.normalize(embeddings[0].float(), dim=-1)
        pixel_features = F.normalize(
            dense[0, pixels[:, 1], pixels[:, 0]].float(), dim=-1
        )
        logits = (pixel_features @ embeddings.T).cpu().numpy()
        scores = logits[np.arange(len(pixels)), logits.argmax(1)]
        centers = selection.selected
        selected, parents = fill_motion_groups(
            selection.labels, scores, centers, total=128
        )
    else:
        # Baseline filling rules operate in native image coordinates.
        spec = SimpleNamespace(
            method="uniform" if method == "grid" else method, model=dino, device=device
        )
        result = baselines.plan(
            spec, rgb, pixels, k, stable_seed(125, caption, method, k), total=128
        )
        centers, selected, parents = (
            result["centers"],
            result["targets"],
            result["parents"],
        )
        # Im2Flow2Act consumes 128 physical slots. Snap empty proposals to the
        # nearest query-time valid pixel rather than pass masked 3D inputs.
        invalid = centers < 0
        if np.any(invalid):
            tree = cKDTree(pixels)
            centers[invalid] = tree.query(result["raw_centers"][invalid])[1]
        selected = np.where(selected >= 0, selected, centers[parents])
    return pixels[centers], pixels[selected], parents


def input_pixels(episode, rgb, query_directory, task, index):
    if query_directory is not None:
        with np.load(
            query_directory / task / f"episode_{index}.npz", allow_pickle=False
        ) as data:
            first = data["tracks"][0]
            return (
                first[(first[:, 2] > 0) & np.isfinite(first).all(1), :2]
                .astype(np.int64)
                .clip(0, 255)
            )
    import cv2

    key = "camera_0/depth"
    if key not in episode:
        # The original RGB generator can be queried at any pixel.
        height, width = rgb.shape[:2]
        y, x = np.indices((height, width))
    else:
        depth = cv2.resize(
            episode[key][0].squeeze(), (256, 256), interpolation=cv2.INTER_NEAREST
        )
        y, x = np.nonzero(np.isfinite(depth) & (depth > 0))
    return np.column_stack((x.ravel(), y.ravel()))


def released_queries(root, tasks, episodes):
    """Use the prepared evaluation dataset's query images and track support."""
    from .data import shards, windows

    known = {}
    for shard in shards("in_distribution", "im2flow2act", root=root):
        for metadata, window in windows(shard):
            source = metadata["source"]
            if (
                source["query"] == 0
                and source["task"] in tasks
                and int(source["episode"]) < episodes
            ):
                key = source["task"], int(source["episode"])
                known[key] = window["rgb"], window["xy"].clip(0, 255)
    missing = {(task, ep) for task in tasks for ep in range(episodes)} - known.keys()
    if missing:
        raise ValueError(
            f"WhereMoves evaluation mirror lacks {len(missing)} first-frame windows"
        )
    return known


def generation(args, data_root, root):
    import cv2
    import timm
    import torch
    import zarr
    from diffusers import AutoencoderKL, DDIMScheduler
    from omegaconf import OmegaConf
    from transformers import (
        CLIPConfig,
        CLIPTextModel,
        CLIPTokenizer,
        CLIPVisionModel,
    )
    from im2flow2act.flow_generation.AnimateFlow import AnimateFlow
    from im2flow2act.flow_generation.AnimationFlowPipeline import AnimationFlowPipeline
    from im2flow2act.flow_generation.animatediff.models.unet import UNet3DConditionModel
    from im2flow2act.flow_generation.dataloader.animateflow_dataset import process_image
    from .center_selection import MODELS
    from .data import artifact, MODEL_REPO
    from .selector import load_selector

    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("Im2Flow2Act AnimateFlow uses CUDA")
    cfg = OmegaConf.load(root / "checkpoints/flow_generation/.hydra/config.yaml")
    base = dict(UNet3DConditionModel.load_config(args.sd_base, subfolder="unet"))
    base["down_block_types"] = ["CrossAttnDownBlock3D"] * 3 + ["DownBlock3D"]
    base["up_block_types"] = ["UpBlock3D"] + ["CrossAttnUpBlock3D"] * 3
    unet = UNet3DConditionModel.from_config(
        base, **OmegaConf.to_container(cfg.unet_additional_kwargs)
    )
    vision = CLIPConfig.from_pretrained(cfg.animateflow_kwargs.clip_model).vision_config
    # The AnimateFlow checkpoint includes the vision weights. Construct the
    # encoder from its config to avoid downloading a second copy of the weights.
    with patch.object(
        CLIPVisionModel,
        "from_pretrained",
        side_effect=lambda *a, **kw: CLIPVisionModel(vision),
    ):
        animate = AnimateFlow(
            unet=unet, **OmegaConf.to_container(cfg.animateflow_kwargs)
        )
    stored = root / "checkpoints/flow_generation/checkpoints/epoch_1800/epoch_1800.ckpt"
    animate.load_state_dict(
        torch.load(stored, map_location="cpu", weights_only=True), strict=True
    )
    animate.eval().requires_grad_(False).to(device)
    vae = (
        AutoencoderKL.from_pretrained(
            str(root / "checkpoints/decoder/checkpoints/epoch_400")
        )
        .to(device)
        .eval()
    )
    encoder = (
        CLIPTextModel.from_pretrained(args.sd_base, subfolder="text_encoder")
        .to(device)
        .eval()
    )
    tokenizer = CLIPTokenizer.from_pretrained(args.sd_base, subfolder="tokenizer")
    pipeline = AnimationFlowPipeline(
        vae, encoder, tokenizer, animate, DDIMScheduler(**cfg.noise_scheduler_kwargs)
    )
    selectors = {}
    for method in args.methods:
        if method in ("ours", "ours_language"):
            language = method == "ours_language"
            weights = args.language_selector if language else args.selector
            weights = weights or artifact(
                MODEL_REPO,
                ("language" if language else "standard") + "/model.safetensors",
            )
            selectors[method] = load_selector(weights, device, language=language)
        elif method in MODELS:
            selectors[method] = (
                timm.create_model(
                    MODELS[method][0], pretrained=True, img_size=(448, 448)
                )
                .eval()
                .to(device)
            )
    prepared = (
        released_queries(args.wheremoves_data, args.tasks, args.episodes)
        if args.wheremoves_data
        else {}
    )
    with torch.inference_mode():
        for task in args.tasks:
            data = zarr.open(str(data_root / task), mode="r")
            for index in range(args.episodes):
                episode = data[f"episode_{index}"]
                frame = episode["camera_0/rgb"][0]
                rgb = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
                caption = str(episode["info"][0]["task_description"])
                pixels = input_pixels(episode, rgb, args.query_pixels, task, index)
                if (task, index) in prepared:
                    rgb, pixels = prepared[task, index]
                grid = native_grid(episode["bbox"][:], *frame.shape[:2])
                image = (
                    process_image(cv2.resize(rgb, (224, 224))).unsqueeze(0).to(device)
                )
                for k in args.ks:
                    for method in args.methods:
                        if method == "native" and k != 128:
                            continue
                        path = (
                            args.output
                            / "plans"
                            / method
                            / f"k{k:03d}"
                            / task
                            / f"episode_{index}.npy"
                        )
                        if method != "native":
                            centers, children, parents = choose(
                                method,
                                rgb,
                                pixels,
                                k,
                                selectors.get(method),
                                selectors.get(method),
                                device,
                                caption,
                            )
                            queries, slots = replace_queries(centers, grid)
                        else:
                            queries = grid
                        rng = torch.Generator(device=device).manual_seed(
                            42 + 1009 * index
                        )
                        tracks = (
                            pipeline(
                                prompt=caption,
                                global_image=image,
                                point_uv=torch.as_tensor(queries, device=device)[None],
                                video_length=32,
                                height=32,
                                width=32,
                                num_inference_steps=40,
                                guidance_scale=8.0,
                                generator=rng,
                                output_type="numpy",
                            )[0]
                            .transpose(2, 3, 0, 1)
                            .reshape(1024, 32, 3)
                        )
                        result = (
                            tracks
                            if method == "native"
                            else policy_plan(tracks, centers, slots, children, parents)
                        )
                        path.parent.mkdir(parents=True, exist_ok=True)
                        with path.with_suffix(".tmp").open("wb") as stream:
                            np.save(stream, result)
                        path.with_suffix(".tmp").replace(path)
                        print(path, flush=True)


def evaluation(args, data_root, root):
    import torch
    from im2flow2act.common.utility.diffusion import load_flow_diffusion_model
    from im2flow2act.common.utility.file import read_pickle
    from im2flow2act.common.utility.model import load_config
    from im2flow2act.diffusion_policy.utility.evaluation import (
        evaluate_flow_diffusion_policy_from_generated_flow,
    )
    from im2flow2act.flow_generation.flow_generator import FlowGenerator

    policy_path = root / "checkpoints/manipulation_policy"
    cfg = load_config(str(policy_path))
    policy, scheduler = load_flow_diffusion_model(
        str(policy_path), 300, use_ema=cfg.training.use_ema
    )
    stats = read_pickle(str(policy_path / "stats.pickle"))
    intrinsic = read_pickle(
        str(args.camera_intrinsics or root / "data_local/simulation/instrinsic_5-1.pkl")
    )
    pose = read_pickle(
        str(args.camera_pose or root / "data_local/simulation/pose_matrix_5-1.pkl")
    )
    eval_function = evaluate_flow_diffusion_policy_from_generated_flow
    if "manual_review" not in inspect.signature(eval_function).parameters:
        raise ValueError(
            "Apply the WhereMoves Im2Flow2Act simulator patch before evaluation"
        )
    original = FlowGenerator.generate_flow
    captured = []
    videos = []
    for task in args.tasks:
        for method in args.methods:
            for k in args.ks:
                if method == "native" and k != 128:
                    continue
                # Native rollouts and cloth folding use the upstream horizon.
                # The other selectors use 20 action chunks on rigid tasks.
                chunks = 25 if method == "native" or task == "folding" else 20
                wins = 0
                for index in range(args.episodes):
                    result = (
                        args.output
                        / "rollouts"
                        / method
                        / f"k{k:03d}"
                        / task
                        / f"episode_{index}"
                    )
                    counts = result / "success_count.json"
                    plans = (
                        args.output
                        / "plans"
                        / method
                        / f"k{k:03d}"
                        / task
                        / f"episode_{index}.npy"
                    )
                    flow = np.load(plans, allow_pickle=False)

                    def replace(instance, rgb, depth, **kwargs):
                        if method == "native":
                            instance.generated_flow_buffer = {
                                "episode_0/generated_flows": flow.copy()
                            }
                            return original(instance, rgb, depth, **kwargs)
                        return flow.copy()

                    with TemporaryDirectory() as directory:
                        single = Path(directory) / task
                        single.mkdir()
                        for name in (".zgroup", ".zattrs"):
                            source = data_root / task / name
                            if source.is_file():
                                (single / name).symlink_to(source)
                        (single / "episode_0").symlink_to(
                            data_root / task / f"episode_{index}",
                            target_is_directory=True,
                        )
                        # Supply the plan from the generation stage to the
                        # upstream policy. The simulator evaluates the actions.
                        with torch.no_grad(), patch.object(
                            FlowGenerator, "generate_flow", replace
                        ):
                            eval_function(
                                model=policy,
                                noise_scheduler=scheduler,
                                num_inference_steps=cfg.num_inference_steps,
                                stats=stats,
                                num_samples=1,
                                env_cfg=cfg.evaluation.gt_env_cfg,
                                data_dirs=[str(single)],
                                num_points=cfg.dataset.num_points,
                                point_tracking_img_size=cfg.dataset.point_tracking_img_size,
                                resize_shape=cfg.dataset.camera_resize_shape,
                                action_dim=cfg.action_dim,
                                obs_horizon=cfg.dataset.obs_horizon,
                                action_horizon=cfg.dataset.action_horizon,
                                target_flow_horizon=cfg.dataset.target_flow_horizon,
                                pred_horizon=cfg.dataset.pred_horizon,
                                point_tracking_camera_id=0,
                                camera_intrinsic=intrinsic,
                                camera_pose_matrix=pose,
                                normalize_pointcloud=cfg.dataset.normalize_pointcloud,
                                result_save_path=str(result),
                                flow_generator_additional_args=dict(
                                    num_points=128,
                                    num_frames=32,
                                    filters=["mv"],
                                    sam_closeness=0.5,
                                    sam_area_thres=3000,
                                    moving_threshold=20,
                                    workspace_depth=1.2,
                                ),
                                seed=42 + 1009 * index,
                                manual_review=task == "folding",
                                action_chunks=chunks,
                            )
                    if task == "folding":
                        recordings = sorted(
                            result.glob("buffer_folding/episode_*/camera_*.mp4")
                        )
                        if not recordings:
                            raise FileNotFoundError(
                                f"No cloth videos recorded under {result}"
                            )
                        for video in recordings:
                            videos.append(
                                dict(
                                    method=method,
                                    K=k,
                                    episode=index,
                                    video=video.relative_to(args.output).as_posix(),
                                )
                            )
                        continue
                    outcome = json.loads(counts.read_text())
                    if len(outcome) != 1 or outcome.get(f"buffer_{task}") not in (0, 1):
                        raise ValueError(f"Expected one simulator outcome in {counts}")
                    wins += int(outcome[f"buffer_{task}"])
                if task == "folding":
                    continue
                captured.append(
                    dict(
                        task=task,
                        method=method,
                        K=k,
                        action_chunks=chunks,
                        successes=wins,
                        episodes=args.episodes,
                        success_percent=100 * wins / args.episodes,
                    )
                )
    for filename, rows in (("results.csv", captured), ("cloth_videos.csv", videos)):
        if not rows:
            continue
        with (args.output / filename).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if videos:
        print(f"Judge cloth folding manually using {args.output / 'cloth_videos.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "evaluate"))
    parser.add_argument("--im2-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--ks", nargs="+", choices=(8, 128), type=int, default=(8, 128))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--sd-base", default="stable-diffusion-v1-5/stable-diffusion-v1-5"
    )
    parser.add_argument("--selector", type=Path)
    parser.add_argument("--language-selector", type=Path)
    parser.add_argument(
        "--query-pixels", type=Path, help="Optional simulator query-pixel annotations"
    )
    parser.add_argument(
        "--wheremoves-data",
        type=Path,
        help="Local WhereMoves evaluation mirror for exact first-frame images and query pixels",
    )
    parser.add_argument("--camera-intrinsics", type=Path)
    parser.add_argument("--camera-pose", type=Path)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 20:
        parser.error("Use 1–20 episodes per task")
    if any(
        len(values) != len(set(values))
        for values in (args.methods, args.tasks, args.ks)
    ):
        parser.error("Choose each task, method and K once")
    if set(args.methods) == {"native"} and 128 not in args.ks:
        parser.error("The native method requires K=128")
    if any(
        (args.output / name).exists()
        for name in ("rollouts", "results.csv", "cloth_videos.csv")
    ):
        parser.error(
            "Rollout output exists. Choose a new --output and generate new plans"
        )
    if args.stage == "generate" and (args.output / "plans").exists():
        parser.error("Plans already exist. Choose a new --output for generation")
    if args.stage == "evaluate" and not (args.output / "plans").is_dir():
        parser.error("Run generate first with the same --output")
    root = args.im2_root.resolve()
    data = (args.dataset_root or root / "data/simulation_evaluation").resolve()
    sys.path.insert(0, str(root))
    os.environ.setdefault("DEV_PATH", str(root.parent))
    from im2flow2act.common.imagecodecs_numcodecs import register_codecs

    register_codecs()
    args.output.mkdir(parents=True, exist_ok=True)
    stage_dir = "plans" if args.stage == "generate" else "rollouts"
    (args.output / stage_dir).mkdir(exist_ok=False)
    (generation if args.stage == "generate" else evaluation)(args, data, root)


if __name__ == "__main__":
    main()
