"""Extract trajectories for the pixels visible in one saved RoboCasa camera frame."""

import argparse
import gzip
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
DEFAULT_CAMERA = CAMERAS[0]


def camera_name(camera):
    if camera is None:
        return None
    if camera in ("0", "1", "2"):
        return CAMERAS[int(camera)]
    return camera.removesuffix("_image")


def parse_video_id(video_id):
    match = re.fullmatch(
        r"(?:(v02_all_tasks|v02_human)/)?([A-Za-z][A-Za-z0-9_]*)/(?:demo|episode)_(\d+)(?:/([A-Za-z0-9_]+))?",
        video_id,
    )
    if match is None:
        raise ValueError(
            "Use TASK/demo_N or TASK/episode_N, optionally followed by /CAMERA"
        )
    collection, task, demo, camera = match.groups()
    return collection, task, int(demo), camera_name(camera)


def window_slice(frame_index, horizon_length, frame_count):
    if frame_index < 0 or horizon_length < 1:
        raise ValueError(
            "Frame index must be nonnegative and horizon length must be positive"
        )
    end = frame_index + horizon_length
    if end > frame_count:
        raise ValueError(
            f"Requested frames [{frame_index}, {end}); video has {frame_count} saved states"
        )
    return slice(frame_index, end)


def read_episode(
    task, demo, frame_index, horizon_length, *, archive=None, raw_root=None
):
    import numpy as np

    if (archive is None) == (raw_root is None):
        raise ValueError("Specify exactly one archive path or raw episode root")
    if archive is not None:
        import h5py

        archive = Path(archive)
        if archive.is_dir():
            candidates = sorted(
                path
                for ext in ("hdf5", "h5")
                if (path := archive / f"{task}.{ext}").is_file()
            )
            if len(candidates) != 1:
                raise ValueError(
                    f"Expected one archive named {task}.hdf5 or {task}.h5 in {archive}"
                )
            archive = candidates[0]
        key = f"data/demo_{demo}"
        with h5py.File(archive, "r") as handle:
            if key not in handle:
                raise ValueError(f"{key} is missing from {archive}")
            record = handle[key]
            states = record["states"]
            selection = window_slice(frame_index, horizon_length, len(states))
            xml = record.attrs["model_file"]
            if isinstance(xml, bytes):
                xml = xml.decode("utf-8")
            env_args = json.loads(handle["data"].attrs.get("env_args", "{}"))
            archive_task = env_args.get("env_name")
            if archive_task and archive_task != task:
                raise ValueError(f"{archive} contains {archive_task}, expected {task}")
            metadata = json.loads(record.attrs.get("ep_meta", "{}"))
            return xml, metadata, np.asarray(states[selection], dtype=np.float64)

    directory = Path(raw_root) / task / f"episode_{demo:06d}"
    with gzip.open(directory / "model.xml.gz", "rt", encoding="utf-8") as stream:
        xml = stream.read()
    metadata = json.loads((directory / "ep_meta.json").read_text(encoding="utf-8"))
    with np.load(directory / "states.npz", allow_pickle=False) as stored:
        states = stored["states"]
        selection = window_slice(frame_index, horizon_length, len(states))
        return xml, metadata, np.asarray(states[selection], dtype=np.float64)


def extract(
    video_id,
    frame_index,
    horizon_length,
    *,
    robocasa_assets,
    robosuite_assets,
    archive=None,
    raw_root=None,
    camera=None,
    height=128,
    width=128,
    depth_visibility=False,
):
    """Return track-major world-space trajectories for consecutive saved states.

    The horizon includes the query state. Future occlusions preserve the track.
    Enable depth_visibility to report geometric visibility alongside the track.
    """
    collection, task, demo, video_camera = parse_video_id(video_id)
    camera = camera_name(camera)
    if camera and video_camera and camera != video_camera:
        raise ValueError("The camera in the video ID must match the explicit camera")
    camera = camera or video_camera or DEFAULT_CAMERA
    if min(height, width) < 1:
        raise ValueError("Image height and width must be positive")
    xml, metadata, states = read_episode(
        task, demo, frame_index, horizon_length, archive=archive, raw_root=raw_root
    )

    import mujoco
    import numpy as np

    from .geometry import _sample_query_pixels, _set_saved_state
    from .tracks import camera_intrinsics_from_fovy
    from .visibility import visible_from_depth
    from .xml_paths import apply_episode_camera_configs, rewrite_asset_paths

    xml, _ = apply_episode_camera_configs(xml, metadata)
    xml, missing = rewrite_asset_paths(
        xml, Path(robocasa_assets), Path(robosuite_assets)
    )
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} simulator assets are missing. First: {missing[0]}"
        )
    model = mujoco.MjModel.from_xml_string(xml)
    sim = mujoco.MjData(model)
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    if camera_id < 0:
        available = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, index)
            for index in range(model.ncam)
        ]
        raise ValueError(f"Unknown camera {camera!r}. Model cameras: {available}")
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    intrinsics = camera_intrinsics_from_fovy(
        np.float32(model.cam_fovy[camera_id]), height, width
    ).astype(np.float32)
    option = mujoco.MjvOption()
    option.geomgroup[:] = 0
    option.geomgroup[1] = 1

    _set_saved_state(model, sim, states[0])
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        renderer.enable_depth_rendering()
        local, geoms, xy = _sample_query_pixels(
            model, sim, renderer, option, camera, camera_id, intrinsics
        )
        if not len(geoms):
            raise ValueError("No pixels hit visual geoms in this camera")
        tracks = np.empty((len(xy), horizon_length, 3), dtype=np.float32)
        camera_xpos = np.empty((horizon_length, 3), dtype=np.float32)
        camera_xmat = np.empty((horizon_length, 3, 3), dtype=np.float32)
        visibility = np.ones((len(xy), horizon_length), dtype=bool)
        for offset, state in enumerate(states):
            if offset:
                _set_saved_state(model, sim, state)
            rotations = sim.geom_xmat[geoms].reshape(-1, 3, 3).astype(np.float32)
            tracks[:, offset] = np.einsum("nij,nj->ni", rotations, local)
            tracks[:, offset] += sim.geom_xpos[geoms].astype(np.float32)
            camera_xpos[offset] = sim.cam_xpos[camera_id]
            camera_xmat[offset] = sim.cam_xmat[camera_id].reshape(3, 3)
            if depth_visibility and offset:
                renderer.update_scene(sim, camera=camera, scene_option=option)
                visibility[:, offset] = visible_from_depth(
                    tracks[:, offset],
                    camera_xpos[offset],
                    camera_xmat[offset],
                    intrinsics,
                    renderer.render(),
                )

    point_index = np.full((height, width), -1, dtype=np.int32)
    point_index[xy[:, 1], xy[:, 0]] = np.arange(len(xy), dtype=np.int32)
    moving = np.linalg.norm(tracks[:, -1] - tracks[:, 0], axis=-1) > 0.001
    prefix = f"{collection}/" if collection else ""
    return dict(
        tracks=tracks,
        xy=xy,
        geom_ids=geoms,
        local_xyz=local,
        visibility=visibility,
        moving=moving,
        pixel_to_track=point_index,
        camera_intrinsics=intrinsics,
        camera_xpos=camera_xpos,
        camera_xmat=camera_xmat,
        frame_indices=np.arange(
            frame_index, frame_index + horizon_length, dtype=np.int64
        ),
        video_id=np.asarray(f"{prefix}{task}/demo_{demo}/{camera}"),
        coordinate_units=np.asarray("meters"),
        visibility_depth_tested=np.asarray(depth_visibility),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-id", required=True, help="TASK/demo_N[/CAMERA]")
    parser.add_argument(
        "--frame-index", required=True, type=int, help="Zero-based query frame"
    )
    parser.add_argument(
        "--horizon-length", required=True, type=int, help="State count including query"
    )
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument(
        "--archive", type=Path, help="Task HDF5 or directory of task archives"
    )
    sources.add_argument(
        "--raw-root", type=Path, help="Root containing TASK/episode_NNNNNN"
    )
    parser.add_argument("--robocasa-assets", required=True, type=Path)
    parser.add_argument("--robosuite-assets", required=True, type=Path)
    parser.add_argument("--camera", help=f"Camera name, defaults to {DEFAULT_CAMERA}")
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth-visibility", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    options = vars(args).copy()
    output = options.pop("output")
    try:
        arrays = extract(**options)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(2, f"Extraction failed: {error}\n")

    import numpy as np

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=output.parent, prefix=f".{output.name}.", delete=False
    ) as temp:
        temporary = Path(temp.name)
        try:
            np.savez_compressed(temp, **arrays)
            temp.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    print(
        f"{output}: {len(arrays['tracks'])} tracks, {len(arrays['frame_indices'])} states"
    )


if __name__ == "__main__":
    main()
