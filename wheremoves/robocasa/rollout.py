"""Run closed-loop RoboCasa episodes and record simulator success counts."""

import argparse
from collections import defaultdict, deque
import csv
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from . import baselines
from .datasets import seed_for
from .prepare import (
    AUDIT,
    COHORTS,
    cohort,
    fingerprint,
    sample_maps,
    task_archive,
    transform,
)
from ..center_selection import MODELS, uniform_selection
from ..control import (
    load_robocasa_model,
    make_batch,
    points_at,
    predict_actions,
    select_queries,
)
from ..data import MODEL_REPO, artifact, sha256_file
from ..recorded_observation import encode_instruction
from ..selector import load_selector

METHODS = (
    "ours",
    "ours_language",
    "random",
    "grid",
    "dinov2",
    "dinov3",
    "sam3",
    "random2048",
    "grid2048",
)


def reset_recording(env, xml, state, metadata):
    from robocasa.scripts.playback_dataset import reset_to
    from robocasa_trajectories.xml_paths import apply_episode_camera_configs

    camera_xml, _ = apply_episode_camera_configs(xml, metadata)
    recorded = {
        camera.get("name"): dict(camera.attrib)
        for camera in ET.fromstring(camera_xml).iter("camera")
    }

    def restore(source):
        tree = ET.fromstring(source)
        for camera in tree.iter("camera"):
            if camera.get("name") in recorded:
                attributes = recorded[camera.get("name")]
                camera.attrib.clear()
                camera.attrib.update(attributes)
        return ET.tostring(tree, encoding="unicode")

    original = env.edit_model_xml
    processors = env._xml_processors
    env.edit_model_xml = lambda source: restore(original(source))
    env._xml_processors = [*processors, restore]
    try:
        reset_to(env, {"model": xml, "states": state, "ep_meta": json.dumps(metadata)})
    finally:
        del env.edit_model_xml
        env._xml_processors = processors
    for fixture in env.fixtures.values():
        if hasattr(fixture, "_turned_on"):
            fixture._turned_on = False
    if type(env).__name__ == "TurnOffMicrowave":
        env.microwave._turned_on = True
    env.update_state()
    context = env.sim._render_context_offscreen
    context.gl_ctx.make_current()
    env.sim.model._model.vis.quality.offsamples = 0
    if context.con.offSamples:
        context.con.free()
        context._set_mujoco_context_and_buffers()


def read_observation(env):
    env.sim._render_context_offscreen.gl_ctx.make_current()
    obs = env._get_observations(force_update=True)
    rgb = np.stack([obs[key][::-1] for key in AUDIT["cameras"]])
    proprio = np.concatenate([obs[key] for key in AUDIT["proprio"]]).astype(np.float32)
    rotation = (
        Rotation.from_quat(obs["robot0_base_quat"]).as_matrix().astype(np.float32)
    )
    return rgb, proprio, rotation


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def decoder_gflops(model, points, conditions):
    """Matrix multiply FLOPs for one WAM call with precomputed conditioning."""
    images, text, _, scene, _ = conditions
    width = model.dim
    attention = sum(
        4 * points * width**2 + 4 * size * width**2 + 4 * points * size * width
        for size in (points, images.shape[1], text.shape[1], scene.shape[1])
    )
    feedforward = 16 * points * width**2
    modulation = 4 * width**2
    projections = 2 * points * width * (2 * 96 + 5 + width)
    timestep = 4 * width**2
    return (
        len(model.blocks) * (attention + feedforward + modulation)
        + projections
        + timestep
    ) / 1e9


def selector_gflops(model, k, language):
    """Matrix multiply FLOPs for the learned selector evaluated on three views."""
    encoder = model.encoder
    width = encoder.embed_dim
    patches = 64
    patch_width = 16 * 16 * 3
    text_tokens = 77 if language else 0
    tokens = patches + encoder.num_prefix_tokens + k + 1 + text_tokens
    decoder = sum(
        8 * tokens * width**2
        + 4 * tokens * tokens * width
        + 4 * tokens * width * block.mlp.fc1.out_features
        for block in encoder.blocks
    )
    projections = (
        2 * patches * patch_width * width
        + 4 * k * width
        + 2 * patches * width * 16**2 * model.dense_embedding_dim
        + 2 * (k + 1) * width * model.dense_embedding_dim
    )
    text_projection = 2 * text_tokens * 512 * width
    return 3 * (decoder + projections + text_projection) / 1e9


def checkpoint_hashes(args):
    paths = {}
    for component, trained in (("trajectory-wam", args.wam), ("policy", args.policy)):
        if trained:
            paths[component] = trained
        else:
            for name in ("model.safetensors", "config.json"):
                filename = f"robocasa/{component}/{name}"
                paths[filename] = artifact(MODEL_REPO, filename, root=args.model_root)
    for method, trained, folder in (
        ("ours", args.selector, "standard"),
        ("ours_language", args.language_selector, "language"),
    ):
        if method in args.methods:
            paths[method] = trained or artifact(
                MODEL_REPO, f"{folder}/model.safetensors", root=args.model_root
            )
    if Path(args.clip_weights).is_file():
        paths["clip"] = Path(args.clip_weights)
    return {name: sha256_file(path) for name, path in paths.items()}


@torch.inference_mode()
def plan(observation, method, k, selector, wam, device, seed, *, flops=False):
    start = time.perf_counter()
    synchronize(device)
    if method in ("ours", "ours_language"):
        selector_text = (
            (observation["text"], observation["text_valid"])
            if method == "ours_language"
            else None
        )
        query, targets, parents = select_queries(
            selector,
            observation["images"],
            observation["valid"],
            k,
            device,
            selector_text,
        )
        query_valid = np.ones(query.shape[:2], dtype=bool)
        target_valid = np.ones(targets.shape[:2], dtype=bool)
    else:
        queries, selected, assignments, query_valid, target_valid = [], [], [], [], []
        for view in range(3):
            y, x = np.nonzero(observation["valid"][view])
            pixels = np.column_stack((x, y))
            if not len(pixels):
                raise ValueError(f"No camera geometry in view {view}")
            if method.endswith("2048"):
                rng = np.random.default_rng(seed_for(seed, view, "oversampling"))
                count = min(len(pixels), 2048)
                if method == "grid2048":
                    centers, _, _ = uniform_selection(pixels, 128, 128, count)
                else:
                    centers = rng.choice(len(pixels), count, replace=False)
                chosen = np.pad(centers, (0, 2048 - count), constant_values=-1)
                queries.append(pixels[chosen.clip(min=0)])
                query_valid.append(chosen >= 0)
            else:
                image = observation["images"][-1, view]
                baseline_seed = seed_for(
                    seed, view, "image_center_baseline", selector.method
                )
                result = (
                    selector.plan(image, pixels, k, observation["instruction"])
                    if method == "sam3"
                    else baselines.plan(selector, image, pixels, k, baseline_seed)
                )
                centers, chosen = result["centers"], result["targets"]
                queries.append(
                    result["raw_centers"]
                    if not len(centers)
                    else np.where(
                        (centers >= 0)[:, None],
                        pixels[centers.clip(min=0)],
                        result["raw_centers"],
                    )
                )
                selected.append(pixels[chosen.clip(min=0)])
                assignments.append(result["parents"] + view * k)
                query_valid.append(centers >= 0)
                target_valid.append(chosen >= 0)
        query, query_valid = np.asarray(queries), np.asarray(query_valid)
        if not method.endswith("2048"):
            targets, parents, target_valid = (
                np.asarray(selected),
                np.concatenate(assignments),
                np.asarray(target_valid),
            )
    synchronize(device)
    selection_ms = (time.perf_counter() - start) * 1000
    batch = make_batch(observation, query.astype(int).clip(0, 127), device)
    batch["valid"] = torch.as_tensor(query_valid.ravel()[None], device=device)
    batch["initial"].masked_fill_(~batch["valid"][:, :, None], 0)
    batch["uv"] = torch.as_tensor(
        query.reshape(-1, 2).astype(np.float32) / 127 * 2 - 1, device=device
    )[None]
    conditioning = wam.conditions(batch)
    synchronize(device)
    start = time.perf_counter()
    displacement = wam(batch, conditioning)
    synchronize(device)
    generation_ms = (time.perf_counter() - start) * 1000
    generation_gflops = (
        decoder_gflops(wam, query.shape[0] * query.shape[1], conditioning)
        if flops
        else None
    )
    selection_gflops = None
    if flops:
        if method in ("ours", "ours_language"):
            selection_gflops = selector_gflops(selector, k, method == "ours_language")
        elif method in ("random", "grid", "random2048", "grid2048"):
            selection_gflops = 0.0
    displacement = displacement[0].float().cpu().numpy()
    if method in ("random2048", "grid2048"):
        # Both baselines use one batch and rank by the largest excursion
        # from the first predicted position over the 32-step horizon.
        start = time.perf_counter()
        delta = displacement - displacement[:, :1]
        score = (delta * delta).sum(-1).max(1).reshape(3, 2048)
        score[~query_valid] = -np.inf
        selected = np.argsort(-score, axis=1, kind="stable")[:, :256]
        targets = query[np.arange(3)[:, None], selected]
        target_valid = query_valid[np.arange(3)[:, None], selected]
        parents = (selected + (2048 * np.arange(3))[:, None]).ravel()
        selection_ms += (time.perf_counter() - start) * 1000
    xyz = points_at(observation["xyz"], targets)
    initial = (
        (xyz - observation["proprio"][-1, :3]) @ observation["base_rotation"]
    ) / 0.25
    subgoals = np.concatenate((initial[:, None], displacement[parents]), axis=1)
    subgoals[~target_valid.ravel()] = 0
    return (
        subgoals,
        target_valid.ravel(),
        generation_ms,
        selection_ms,
        generation_gflops,
        selection_gflops,
    )


def run_episode(
    row,
    archive,
    method,
    k,
    selector,
    wam,
    policy,
    device,
    clip_weights,
    text_cache,
    max_steps,
    profile_flops,
):
    import mujoco
    import robocasa  # noqa: F401
    import robosuite

    with h5py.File(archive, "r") as handle:
        kwargs = json.loads(handle["data"].attrs["env_args"])["env_kwargs"]
        demo = handle[f"data/{row['demo']}"]
        state, xml = demo["states"][0], demo.attrs["model_file"]
        metadata = json.loads(demo.attrs["ep_meta"])
    if row.get("source_sha256") and fingerprint(xml, state) != row["source_sha256"]:
        raise ValueError(
            f"Saved episode does not match the paper cohort: {row['task']}/{row['demo']}"
        )
    caption = metadata["lang"].strip()
    if caption not in text_cache:
        text_cache[caption] = encode_instruction(caption, clip_weights, device)
    seed = int(row["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    kwargs.update(
        env_name=row["task"],
        seed=seed,
        use_object_obs=False,
        use_camera_obs=True,
        has_renderer=False,
        has_offscreen_renderer=True,
        ignore_done=True,
    )
    env = robosuite.make(**kwargs)
    try:
        reset_recording(env, xml, state, metadata)
        model, sim = env.sim.model._model, env.sim.data._data
        timings = []
        success, step = False, 0
        horizon = (
            min(int(row["horizon"]), max_steps) if max_steps else int(row["horizon"])
        )
        first = read_observation(env)
        history = deque((first, first), maxlen=2)
        with mujoco.Renderer(
            model, height=128, width=128
        ) as renderer, torch.inference_mode():
            renderer.enable_depth_rendering()
            while step < horizon and not success:
                geoms, local = sample_maps(model, sim, renderer)
                valid = geoms >= 0
                xyz = transform(
                    local,
                    np.maximum(geoms, 0),
                    sim.geom_xpos.astype(np.float32),
                    sim.geom_xmat.reshape(-1, 3, 3).astype(np.float32),
                )
                xyz[~valid] = 0
                text, text_valid = text_cache[caption]
                observation = dict(
                    images=np.stack([value[0] for value in history]),
                    proprio=np.stack([value[1] for value in history]),
                    base_rotation=history[-1][2],
                    xyz=xyz,
                    valid=valid,
                    text=text,
                    text_valid=text_valid,
                    instruction=caption,
                )
                subgoals, mask, generation, selection, gflops, select_flops = plan(
                    observation,
                    method,
                    k,
                    selector,
                    wam,
                    device,
                    seed_for(seed, step, "flow"),
                    flops=profile_flops and not timings,
                )
                timings.append(
                    dict(
                        generation_ms=generation,
                        selection_ms=selection,
                        generation_GFLOPs=gflops,
                        selection_GFLOPs=select_flops,
                    )
                )
                torch.manual_seed(seed_for(seed, step, "action") % (2**63 - 1))
                actions = predict_actions(observation, subgoals, mask, policy, device)[
                    "action"
                ]
                if not np.isfinite(actions).all():
                    raise ValueError("Nonfinite policy action")
                for action in actions:
                    env.sim._render_context_offscreen.gl_ctx.make_current()
                    env.step(
                        np.r_[action, [0.0, 0.0, 0.0, 0.0, -1.0]].astype(np.float32)
                    )
                    step += 1
                    success = bool(env._check_success())
                    if success or step >= horizon:
                        break
                    history.append(read_observation(env))
        return dict(
            **row, K=k, method=method, success=success, steps=step, timings=timings
        )
    finally:
        env.close()


def write_summary(records, output):
    grouped = defaultdict(list)
    for item in records:
        grouped[item["method"], item["K"], item["task"], item["split"]].append(item)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "method",
                "K",
                "task",
                "split",
                "successes",
                "episodes",
                "success_percent",
                "generation_GFLOPs",
                "selection_GFLOPs",
                "generation_ms",
                "selection_ms",
            ),
        )
        writer.writeheader()
        for (method, k, task, split), items in sorted(grouped.items()):
            timings = [row for record in items for row in record["timings"]]
            flops = [
                row["generation_GFLOPs"]
                for row in timings
                if row["generation_GFLOPs"] is not None
            ]
            selections = [
                row.get("selection_GFLOPs")
                for row in timings
                if row.get("selection_GFLOPs") is not None
            ]
            successes = sum(row["success"] for row in items)
            writer.writerow(
                dict(
                    method=method,
                    K=k,
                    task=task,
                    split=split,
                    successes=successes,
                    episodes=len(items),
                    success_percent=100 * successes / len(items),
                    generation_GFLOPs=np.mean(flops) if flops else "",
                    selection_GFLOPs=np.mean(selections) if selections else "",
                    generation_ms=np.mean([row["generation_ms"] for row in timings]),
                    selection_ms=np.mean([row["selection_ms"] for row in timings]),
                )
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path)
    parser.add_argument(
        "--archive",
        type=Path,
        help="Run one explicit archive/demo instead of the frozen cohort",
    )
    parser.add_argument("--task")
    parser.add_argument("--demo", default="demo_1")
    parser.add_argument(
        "--cohort", type=Path, default=COHORTS / "robocasa_rollouts.csv"
    )
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument(
        "--profile-flops",
        action="store_true",
        help="Profile decoder operations on the first replan of each episode",
    )
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=("ours",))
    parser.add_argument(
        "--ks", nargs="+", type=int, default=(4, 8, 16, 32, 64, 128, 256)
    )
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--selector", type=Path)
    parser.add_argument("--language-selector", type=Path)
    parser.add_argument("--wam", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--clip-weights", default="ViT-B/32")
    parser.add_argument(
        "--assets-archive",
        type=Path,
        help="Optional v0.2 Objaverse zip for older object XML",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        not 0 <= args.shard < args.num_shards
        or (args.limit is not None and args.limit < 1)
        or (args.max_steps is not None and args.max_steps < 1)
    ):
        parser.error("Use positive limits and a valid shard index")
    if (args.archive is None) == (args.archives is None) or (
        args.archive and not args.task
    ):
        parser.error("Supply --archives, or --archive with --task")
    if any(k < 1 or k > 256 for k in args.ks) or (
        any(method not in ("ours", "ours_language") for method in args.methods)
        and any(256 % k for k in args.ks)
    ):
        parser.error(
            "Use K between 1 and 256, with divisors of 256 for baseline methods"
        )
    if len(set(args.methods)) != len(args.methods) or len(set(args.ks)) != len(args.ks):
        parser.error("Choose each method and K once")
    config_path = args.output / "rollout_config.json"
    if (
        not config_path.is_file()
        and args.output.exists()
        and any(args.output.iterdir())
    ):
        parser.error(
            "Rollout directory contains unverified files. Choose a fresh --output"
        )
    if config_path.exists() and not args.resume:
        parser.error("Choose a fresh --output or explicitly --resume this run")
    if args.assets_archive:
        from .assets import install

        install(args.assets_archive)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model_options = dict(model_root=args.model_root)
    wam = load_robocasa_model(
        "trajectory-wam", device, checkpoint=args.wam, **model_options
    )
    policy = load_robocasa_model(
        "policy", device, checkpoint=args.policy, **model_options
    )
    selectors = {}
    for name in args.methods:
        if name in ("ours", "ours_language"):
            language = name == "ours_language"
            weights = args.language_selector if language else args.selector
            weights = weights or artifact(
                MODEL_REPO,
                ("language" if language else "standard") + "/model.safetensors",
                root=args.model_root,
            )
            selectors[name] = load_selector(weights, device, language=language)
        elif name in MODELS:
            import timm

            model = (
                timm.create_model(MODELS[name][0], pretrained=True, img_size=(448, 448))
                .eval()
                .to(device)
            )
            selectors[name] = SimpleNamespace(method=name, model=model, device=device)
        elif name == "sam3":
            from .semantic import SemanticSelection

            selectors[name] = SemanticSelection(device)
        else:
            selectors[name] = SimpleNamespace(
                method="uniform" if name == "grid" else name
            )
    rows = (
        [
            dict(
                task=args.task,
                demo=args.demo,
                seed="10000",
                horizon="500",
                split="custom",
            )
        ]
        if args.archive
        else [
            row
            for row in cohort(args.cohort)
            if row["split"] == args.split
            and (not args.tasks or row["task"] in args.tasks)
        ][: args.limit]
    )
    rows = rows[args.shard :: args.num_shards]
    if not rows:
        parser.error("No rollout episodes selected")
    args.output.mkdir(parents=True, exist_ok=True)
    configuration = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in ("resume", "output")
    }
    configuration["checkpoint_sha256"] = checkpoint_hashes(args)
    configuration["cohort_sha256"] = (
        sha256_file(args.cohort) if not args.archive else None
    )
    configuration = json.loads(json.dumps(configuration))
    if config_path.is_file():
        if json.loads(config_path.read_text()) != configuration:
            raise ValueError(
                "Existing rollout configuration, cohort or checkpoint contents differ"
            )
    else:
        with config_path.open("x", encoding="utf-8") as stream:
            json.dump(configuration, stream, indent=2)
    records, text_cache = [], {}
    for name in args.methods:
        for k in (2048,) if name.endswith("2048") else args.ks:
            for row in rows:
                archive = args.archive or task_archive(args.archives, row["task"])
                target = (
                    args.output
                    / name
                    / f"k{k:04d}"
                    / row["task"]
                    / (row["demo"] + ".json")
                )
                if args.resume and target.is_file():
                    result = json.loads(target.read_text())
                    expected = dict(row, method=name, K=k)
                    if any(
                        result.get(field) != value for field, value in expected.items()
                    ):
                        raise ValueError(f"Mismatched rollout receipt: {target}")
                    records.append(result)
                    continue
                result = run_episode(
                    row,
                    archive,
                    name,
                    k,
                    selectors[name],
                    wam,
                    policy,
                    device,
                    args.clip_weights,
                    text_cache,
                    args.max_steps,
                    args.profile_flops,
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                stage = target.with_suffix(".tmp")
                stage.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                stage.replace(target)
                records.append(result)
                print(
                    f"{name} K={k} {row['task']}/{row['demo']} success={result['success']}",
                    flush=True,
                )
    write_summary(records, args.output / "results.csv")


if __name__ == "__main__":
    main()
