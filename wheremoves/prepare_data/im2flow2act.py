"""Export unclustered windows from Im2Flow2Act's released training episodes."""

import argparse
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

THRESHOLDS = {
    "simulated_play": {"rigid": 20.0, "articulated": 5.0, "deformable": 2.5},
    "simulation_sphere_demonstration": {
        "pickNplace": 20.0,
        "pouring": 20.0,
        "drawer_open": 5.0,
    },
}


def motion_candidates(tracks, indices, threshold, device):
    import torch

    duration = len(tracks)
    chunk = max(1, min(512, 1_000_000 // duration**2))
    moving = np.zeros(len(indices), dtype=bool)
    with torch.no_grad():
        for start in range(0, len(indices), chunk):
            batch = torch.as_tensor(
                tracks[:, indices[start : start + chunk]], device=device
            ).transpose(0, 1)
            points = batch[..., :2]
            visible = batch[..., 2] == 1
            distance = torch.cdist(points, points)
            distance.masked_fill_(~(visible[:, :, None] & visible[:, None, :]), 0)
            moving[start : start + chunk] = (
                (distance.amax(dim=(1, 2)) > threshold).cpu().numpy()
            )
    return indices[moving]


def candidate_mask(tracks, bound, robot, category, collection, task, episode, device):
    x, y = tracks[0, :, :2].T
    keep = (
        bound
        & (tracks[0, :, 2] == 1)
        & ~robot
        & (y >= 15)
        & ~((x > 100) & (y < 100))
        & ~((x < 40) & (y < 100))
    )
    if collection == "simulation_sphere_demonstration":
        keep &= category == (3 if task == "drawer_open" else 2)
    elif task != "rigid":
        h, w = episode["camera_0/depth"].shape[1:3]
        inside = np.zeros(len(x), dtype=bool)
        for left, top, right, bottom in np.asarray(episode["bbox"][:]).reshape(-1, 4):
            inside |= (
                (x > left * 256 / w)
                & (x < right * 256 / w)
                & (y > top * 256 / h)
                & (y < bottom * 256 / h)
            )
        keep &= inside
    selected = motion_candidates(
        tracks, np.flatnonzero(keep), THRESHOLDS[collection][task], device
    )
    keep[:] = False
    keep[selected] = True
    return keep


def query_image(episode, index, raw_frame):
    import cv2

    image = (
        episode["rgb_arr"][index]
        if "rgb_arr" in episode
        else episode["camera_0/rgb"][raw_frame]
    )
    return cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)


def export(args):
    root = args.im2_root.resolve()
    sys.path.insert(0, str(root))
    os.environ.setdefault("DEV_PATH", str(root.parent))
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import pyexpat  # noqa: F401
    import zarr
    from im2flow2act.common.imagecodecs_numcodecs import register_codecs
    from im2flow2act.common.utility.file import read_pickle
    from im2flow2act.common.utility.model import load_config
    from .im2_replay import extract_episode
    from .exclusions import DRAWER_SCENES

    register_codecs()
    config = load_config(str(root / "checkpoints/manipulation_policy"))
    calibration = root / "data_local/simulation"
    intrinsic = read_pickle(str(calibration / "instrinsic_5-1.pkl"))
    pose = read_pickle(str(calibration / "pose_matrix_5-1.pkl"))
    tasks = args.tasks or THRESHOLDS[args.collection]
    if set(tasks) - THRESHOLDS[args.collection].keys():
        raise ValueError(f"Invalid tasks for {args.collection}: {tasks}")
    destination = args.output / args.collection
    count = 0
    with TemporaryDirectory(prefix="wheremoves-im2flow2act-") as scratch:
        for task in tasks:
            source = zarr.open_group(
                str(root / "data" / args.collection / task), mode="r"
            )
            for name in sorted(
                source.group_keys(), key=lambda name: int(name.split("_")[-1])
            ):
                if f"{args.collection}/{task}/{name}" in DRAWER_SCENES:
                    continue
                episode = source[name]
                episode_index = int(name.rsplit("_", 1)[1])
                if episode_index % args.parts != args.part:
                    continue
                samples = episode["sample_indices"][:].astype(np.int64)
                states = np.minimum(
                    samples * int(config.dataset.downsample_rate),
                    len(episode["qpos"]) - 1,
                )
                for frame in range(0, len(samples) - 1, 10):
                    path = destination / task / name / f"{frame:06d}.npz"
                    if path.is_file():
                        continue
                    tracks, bound, robot, category = extract_episode(
                        episode,
                        states[frame:],
                        config.evaluation.gt_env_cfg,
                        intrinsic,
                        pose,
                        Path(scratch),
                    )
                    candidates = candidate_mask(
                        tracks,
                        bound,
                        robot,
                        category,
                        args.collection,
                        task,
                        episode,
                        args.device,
                    )
                    indices = np.flatnonzero(bound)
                    rgb = query_image(episode, samples[frame], states[frame])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with NamedTemporaryFile(dir=path.parent) as temporary:
                        np.savez_compressed(
                            temporary,
                            source_id=path.relative_to(args.output).parent.as_posix(),
                            frame=frame,
                            camera=0,
                            rgb=rgb,
                            xy=np.stack((indices % 256, indices // 256), axis=1).astype(
                                np.uint16
                            ),
                            tracks=tracks[:, indices, :2].transpose(1, 0, 2),
                            candidates=candidates[indices],
                        )
                        temporary.flush()
                        path.hardlink_to(temporary.name)
                    count += 1
                    if args.limit == count:
                        print(f"{count:,} Im2Flow2Act query windows exported")
                        return
    print(f"{count:,} Im2Flow2Act query windows exported")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--im2-root", type=Path, required=True)
    parser.add_argument("--collection", choices=tuple(THRESHOLDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts or (args.limit is not None and args.limit < 1):
        parser.error("Choose a valid zero-based part and a positive limit")
    export(args)


if __name__ == "__main__":
    main()
