"""Build compact simulator caches from the RoboCasa v0.2 demonstrations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
import multiprocessing
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from robocasa_trajectories.extract import CAMERAS

PROPRIO = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
VIEWS = tuple(camera + "_image" for camera in CAMERAS)
AUDIT = dict(
    cameras=list(VIEWS),
    proprio=list(PROPRIO),
    shapes={
        **{key: [128, 128, 3] for key in VIEWS},
        **dict(zip(PROPRIO, ([3], [4], [2]))),
    },
    action_indices=list(range(7)),
    raw_action_dim=12,
)
COHORTS = Path(__file__).with_name("cohorts")


def cohort(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def training_rows(component, path=None, tasks=None, limit=None):
    suffix = ".csv.gz" if component == "wam" else ".csv"
    rows = cohort(path or COHORTS / f"robocasa_{component}_train{suffix}")
    return [row for row in rows if not tasks or row["task"] in tasks][:limit]


def cache_path(root, component, row):
    return root / component / row["source"] / row["task"] / (row["demo"] + ".h5")


def task_archive(root, task):
    paths = [root / (task + suffix) for suffix in (".hdf5", ".h5")]
    found = [path for path in paths if path.is_file()]
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one of {paths}")
    return found[0]


def fingerprint(xml, initial_state):
    return hashlib.sha256(
        xml.encode() + np.asarray(initial_state, dtype="<f8").tobytes()
    ).hexdigest()


def sample_maps(model, sim, renderer):
    import mujoco
    from robocasa_trajectories.geometry import _sample_query_pixels
    from robocasa_trajectories.tracks import camera_intrinsics_from_fovy

    option = mujoco.MjvOption()
    option.geomgroup[:] = 0
    option.geomgroup[1] = 1
    maps = np.full((3, 128, 128), -1, dtype=np.int32)
    local = np.zeros((*maps.shape, 3), dtype=np.float32)
    for index, name in enumerate(CAMERAS):
        camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if camera < 0:
            raise ValueError(f"Scene lacks camera {name}")
        intrinsic = camera_intrinsics_from_fovy(
            model.cam_fovy[camera], 128, 128
        ).astype(np.float32)
        points, ids, xy = _sample_query_pixels(
            model, sim, renderer, option, name, camera, intrinsic
        )
        u, v = xy.T
        maps[index, v, u] = ids
        local[index, v, u] = points
    return maps, local


def transform(local, ids, positions, rotations):
    return np.einsum("...ij,...j->...i", rotations[ids], local) + positions[ids]


def moving_points(local, ids, positions, rotations):
    """Find query-visible points moving by more than 1 mm from the first state."""
    active_geom = np.any(positions != positions[:1], axis=(0, 2))
    active_geom |= np.any(rotations != rotations[:1], axis=(0, 2, 3))
    active = np.flatnonzero((ids >= 0) & active_geom[np.maximum(ids, 0)])
    moving = np.zeros(len(ids), dtype=bool)
    for start in range(0, len(active), 2048):
        selected = active[start : start + 2048]
        points = np.einsum("tnij,nj->tni", rotations[:, ids[selected]], local[selected])
        points += positions[:, ids[selected]]
        delta = points - points[:1]
        moving[selected] = np.max(np.sum(delta * delta, axis=-1), axis=0) > 0.001**2
    return moving


def store_array(handle, key, value):
    handle.create_dataset(
        key,
        data=value,
        compression="gzip",
        compression_opts=1,
        chunks=(1, *value.shape[1:]),
        shuffle=True,
    )


def prepare_episode(job):
    component, root, archive, assets, row = job
    import pyexpat  # noqa: F401
    import mujoco
    from robocasa_trajectories.geometry import _set_saved_state
    from robocasa_trajectories.xml_paths import (
        apply_episode_camera_configs,
        rewrite_asset_paths,
    )

    output = cache_path(root, component, row)
    if output.is_file():
        with h5py.File(output, "r") as prepared:
            if prepared.attrs["schema"] != 1 or prepared.attrs["frames"] != int(
                row["frames"]
            ):
                raise ValueError(f"Cache differs from the cohort: {output}")
        return output
    with h5py.File(archive, "r") as source:
        episode = source[f"data/{row['demo']}"]
        states = episode["states"][:]
        if len(states) != int(row["frames"]):
            raise ValueError(
                f"{archive}:{episode.name} has {len(states)} states, expected {row['frames']}"
            )
        xml = episode.attrs["model_file"]
        metadata = json.loads(episode.attrs["ep_meta"])
        identity = fingerprint(xml, states[0])
        if row.get("fingerprint") and identity != row["fingerprint"]:
            raise ValueError(f"Saved model or initial state differs for {episode.name}")
        xml, _ = apply_episode_camera_configs(xml, metadata)
        xml, missing = rewrite_asset_paths(xml, *assets)
        if missing:
            raise FileNotFoundError(
                f"First missing asset for {episode.name}: {missing[0]}"
            )
        model = mujoco.MjModel.from_xml_string(xml)
        sim = mujoco.MjData(model)
        frames = np.arange(0, len(states), 10 if component == "wam" else len(states))
        if row.get("queries") and len(frames) != int(row["queries"]):
            raise ValueError(f"Unexpected query count for {episode.name}")
        maps = np.empty((len(frames), 3, 128, 128), dtype=np.int32)
        local = np.empty((*maps.shape, 3), dtype=np.float32)
        positions = np.empty((len(states), model.ngeom, 3), dtype=np.float32)
        rotations = np.empty((len(states), model.ngeom, 3, 3), dtype=np.float32)
        queries = {frame: index for index, frame in enumerate(frames)}
        with mujoco.Renderer(model, height=128, width=128) as renderer:
            renderer.enable_depth_rendering()
            for frame, state in enumerate(states):
                _set_saved_state(model, sim, state)
                positions[frame] = sim.geom_xpos
                rotations[frame] = sim.geom_xmat.reshape(-1, 3, 3)
                if frame in queries:
                    maps[queries[frame]], local[queries[frame]] = sample_maps(
                        model, sim, renderer
                    )
        obs = episode["obs"]
        proprio = np.concatenate([obs[key][:] for key in PROPRIO], axis=-1).astype(
            np.float32
        )
        rotation = (
            Rotation.from_quat(obs["robot0_base_quat"][:])
            .as_matrix()
            .astype(np.float32)
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=output.parent, delete=False) as temporary:
            path = Path(temporary.name)
        try:
            with h5py.File(path, "w") as target:
                for key, value in dict(
                    queries=frames,
                    geom_id=maps,
                    local_xyz=local,
                    geom_xpos=positions,
                    geom_xmat=rotations,
                    proprio=proprio,
                    base_rotation=rotation,
                ).items():
                    store_array(target, key, value)
                if component == "wam":
                    history = np.column_stack((np.maximum(0, frames - 1), frames))
                    indices, inverse = np.unique(history, return_inverse=True)
                    images = np.stack(
                        [
                            obs[key][indices][inverse].reshape(
                                *history.shape, 128, 128, 3
                            )
                            for key in VIEWS
                        ],
                        axis=2,
                    )
                    store_array(target, "images", images)
                    moving = np.zeros_like(maps, dtype=bool)
                    for index, frame in enumerate(frames):
                        stop = min(frame + 33, len(states))
                        moving[index] = moving_points(
                            local[index].reshape(-1, 3),
                            maps[index].ravel(),
                            positions[frame:stop],
                            rotations[frame:stop],
                        ).reshape(3, 128, 128)
                    store_array(target, "moving", moving)
                else:
                    target.create_dataset(
                        "action", data=episode["actions"][:, :7].astype(np.float32)
                    )
                    rgb = target.create_dataset(
                        "images",
                        (len(states), 3, 128, 128, 3),
                        dtype=np.uint8,
                        chunks=(1, 3, 128, 128, 3),
                        compression="gzip",
                        compression_opts=1,
                    )
                    hist = np.zeros((3, 3, 256), dtype=np.int64)
                    for start in range(0, len(states), 32):
                        block = np.stack(
                            [obs[key][start : start + 32] for key in VIEWS], axis=1
                        )
                        rgb[start : start + len(block)] = block
                        for view in range(3):
                            for channel in range(3):
                                hist[view, channel] += np.bincount(
                                    block[:, view, :, :, channel].ravel(), minlength=256
                                )
                    target.create_dataset("rgb_histogram", data=hist)
                    ids = maps[0].ravel()
                    points = local[0].reshape(-1, 3)
                    moving = target.create_dataset(
                        "moving",
                        (len(states), len(ids)),
                        dtype=bool,
                        chunks=(1, len(ids)),
                        compression="gzip",
                        compression_opts=1,
                    )
                    for frame in range(len(states)):
                        start, stop = (
                            min(frame + 1, len(states) - 1),
                            min(frame + 33, len(states)),
                        )
                        moving[frame] = moving_points(
                            points, ids, positions[start:stop], rotations[start:stop]
                        )
                target.attrs.update(
                    schema=1,
                    instruction=metadata["lang"].strip(),
                    frames=len(states),
                    fingerprint=identity,
                )
            path.replace(output)
        finally:
            path.unlink(missing_ok=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=("wam", "policy"))
    parser.add_argument("--human", type=Path, required=True)
    parser.add_argument("--mimicgen", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robocasa-assets", type=Path, required=True)
    parser.add_argument("--robosuite-assets", type=Path, required=True)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    if (
        not 0 <= args.shard < args.num_shards
        or args.workers < 1
        or (args.limit is not None and args.limit < 1)
    ):
        parser.error(
            "Use positive worker, shard count and limit values and a valid shard index"
        )
    rows = training_rows(args.component, args.cohort, args.tasks, args.limit)[
        args.shard :: args.num_shards
    ]
    if not rows:
        parser.error("No demonstrations selected")
    jobs, archives = [], {}
    assets = (args.robocasa_assets, args.robosuite_assets)
    for row in rows:
        key = row["source"], row["task"]
        if key not in archives:
            root = args.human if row["source"] == "human" else args.mimicgen
            if root is None:
                parser.error("--mimicgen is required for selected MimicGen episodes")
            archives[key] = task_archive(root, row["task"])
        jobs.append((args.component, args.output, archives[key], assets, row))
    if args.workers == 1:
        for index, job in enumerate(jobs, 1):
            print(f"{index}/{len(jobs)} {prepare_episode(job)}", flush=True)
    else:
        with ProcessPoolExecutor(
            args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for index, path in enumerate(pool.map(prepare_episode, jobs), 1):
                print(f"{index}/{len(jobs)} {path}", flush=True)


if __name__ == "__main__":
    main()
