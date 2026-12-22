"""Source adapters for unclustered query RGB and trajectories."""

from dataclasses import dataclass
import os
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory
import warnings

import numpy as np

from .exclusions import EXCLUDED


@dataclass
class Window:
    source_id: str
    frame: int
    camera: int
    rgb: np.ndarray
    xy: np.ndarray
    tracks: np.ndarray
    candidates: np.ndarray | None = None


def partition(items, args):
    return (item for index, item in enumerate(items) if index % args.parts == args.part)


def load_windows(args):
    paths = sorted(args.input.rglob("*.npz")) if args.input.is_dir() else [args.input]
    if not paths:
        raise FileNotFoundError(f"No unclustered NPZ windows under {args.input}")
    for path in partition(paths, args):
        with np.load(path, allow_pickle=False) as data:
            source_id = str(data["source_id"].item())
            if source_id in EXCLUDED[args.source]:
                continue
            yield Window(
                source_id,
                int(data["frame"]),
                int(data["camera"]),
                data["rgb"],
                data["xy"],
                data["tracks"],
                data.get("candidates"),
            )


def robocasa(args):
    import h5py
    from ..robocasa.prepare import cache_path, prepare_episode

    def records(archives):
        for path in archives:
            with h5py.File(path, "r") as archive:
                group = archive["data"]
                for demo in sorted(group, key=lambda key: int(key.rsplit("_", 1)[1])):
                    yield (
                        path,
                        dict(
                            source="mimicgen",
                            task=path.stem,
                            demo=demo,
                            frames=len(group[demo]["states"]),
                        ),
                    )

    def episode_windows(path, row):
        with h5py.File(path, "r") as episode:
            positions, rotations = episode["geom_xpos"][:], episode["geom_xmat"][:]
            source_id = f'v02_all_tasks/{row["task"]}/episode_{int(row["demo"].split("_")[-1]):06d}'
            for index, frame in enumerate(episode["queries"][:]):
                stop = frame + 33
                if stop > len(positions):
                    break
                current, local = episode["geom_id"][index], episode["local_xyz"][index]
                images = episode["images"][index, -1]
                for camera, (ids, points, rgb) in enumerate(
                    zip(current, local, images)
                ):
                    y, x = np.where(ids >= 0)
                    geoms = ids[y, x]
                    xyz = np.einsum(
                        "tnij,nj->nti", rotations[frame:stop, geoms], points[y, x]
                    )
                    xyz += positions[frame:stop, geoms].transpose(1, 0, 2)
                    yield Window(
                        source_id,
                        int(frame),
                        camera,
                        rgb,
                        np.stack((x, y), axis=1),
                        xyz,
                    )

    archives = (
        sorted((*args.input.glob("*.hdf5"), *args.input.glob("*.h5")))
        if args.input.is_dir()
        else [args.input]
    )
    if not archives:
        raise FileNotFoundError(
            f"No RoboCasa v0.2 MimicGen task archives under {args.input}"
        )
    with TemporaryDirectory(prefix="wheremoves-robocasa-") as scratch:
        root = args.robocasa_cache or Path(scratch)
        assets = (args.robocasa_assets, args.robosuite_assets)
        for path, row in partition(records(archives), args):
            demo = int(row["demo"].rsplit("_", 1)[1])
            if (
                f"v02_all_tasks/{row['task']}/episode_{demo:06d}"
                in EXCLUDED["robocasa"]
            ):
                continue
            cached = cache_path(root, "wam", row)
            if not cached.is_file() and not all(assets):
                raise ValueError(
                    "Set ROBOCASA_ASSETS and ROBOSUITE_ASSETS or pass their CLI options"
                )
            prepare_episode(("wam", root, path, assets, row))
            yield from episode_windows(cached, row)
            if args.robocasa_cache is None:
                cached.unlink()


class SynthVerseAnnotation(pickle.Unpickler):
    """Read the upstream NumPy dictionary with only numerical constructors."""

    def find_class(self, module, name):
        if module == "numpy" and name in ("dtype", "ndarray"):
            return getattr(np, name)
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name in (
            "_reconstruct",
            "scalar",
        ):
            return getattr(
                np._core.multiarray if hasattr(np, "_core") else np.core.multiarray,
                name,
            )
        raise pickle.UnpicklingError(
            f"Unsupported SynthVerse annotation type {module}.{name}"
        )


def synthverse(args):
    import cv2
    from numpy.lib import format as npy

    def read(path):
        with path.open("rb") as stream:
            version = npy.read_magic(stream)
            header = {
                (1, 0): npy.read_array_header_1_0,
                (2, 0): npy.read_array_header_2_0,
            }.get(version)
            if header is None:
                raise ValueError(f"Unsupported annotation version {version}")
            shape, _, dtype = header(stream)
            if shape or not dtype.hasobject:
                raise ValueError(
                    "Expected a scalar dictionary of SynthVerse annotations"
                )
            return SynthVerseAnnotation(stream, encoding="latin1").load().item()

    sequences = sorted(
        (path, category)
        for category in ("embodied", "human")
        for path in args.input.rglob("*.npy")
        if category in path.relative_to(args.input).parts
        and (path.parent / "frames").is_dir()
    )
    if not sequences:
        raise FileNotFoundError(
            f"No SynthVerse Embodied or Human sequences under {args.input}"
        )
    for annotation, category in partition(sequences, args):
        source_id = f"data/train/{category}/{category}/{annotation.stem}"
        if source_id in EXCLUDED["synthverse"]:
            continue
        try:
            data = read(annotation)
            tracks, coords, occluded = (
                data[k] for k in ("traj_3d", "coords", "occluded")
            )
        except (EOFError, pickle.UnpicklingError, ValueError, KeyError) as error:
            warnings.warn(f"Skipping {annotation}: {error}")
            continue
        frames = {
            int(path.stem): path
            for path in (annotation.parent / "frames").glob("*.png")
            if path.stem.isdecimal()
        }
        first = 0 if 0 in frames else 1
        for query in range(0, len(tracks) - 48, 20):
            if any(frame + first not in frames for frame in range(query, query + 49)):
                continue
            bgr = cv2.imread(str(frames[query + first]), cv2.IMREAD_COLOR)
            if bgr is None:
                warnings.warn(
                    f"Skipping unreadable query image {frames[query + first]}"
                )
                continue
            h, w = bgr.shape[:2]
            divisor = 2 if category == "human" or (w, h) == (640, 480) else 4
            size = round(w / divisor), round(h / divisor)
            rgb = cv2.cvtColor(
                cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
            )
            xy = coords[query]
            valid = (
                ~occluded[query].astype(bool)
                & np.isfinite(xy).all(1)
                & (xy >= 0).all(1)
                & (xy < [w, h]).all(1)
            )
            scale = np.array(size) / [w, h]
            xy = np.clip((xy[valid] + 0.5) * scale - 0.5, [0, 0], np.array(size) - 1)
            xyz = tracks[query : query + 49, valid]
            if category == "embodied":
                # Recover world coordinates for Embodied tracks by applying
                # the inverse camera transform twice at each frame.
                inverse = np.linalg.inv(
                    data["matrix_world"][query : query + 49].astype(np.float64)
                )
                repair = inverse @ inverse
                xyz = (
                    np.einsum("tij,tnj->tni", repair[:, :3, :3], xyz)
                    + repair[:, None, :3, 3]
                )
            yield Window(
                source_id,
                query,
                0,
                rgb,
                xy,
                xyz.transpose(1, 0, 2),
            )


def syn4d(args):
    import cv2

    if args.syn4d_code is None or args.syn4d_metadata is None:
        raise ValueError("Pass --syn4d-code and --syn4d-metadata for native Syn4D data")
    sys.path.insert(0, str(args.syn4d_code.resolve()))
    from syn4d_track import Syn4D_Track
    from utils import ImgNorm

    class ConsecutiveWindows(Syn4D_Track):
        window_start = 0

        def get_seq_from_start_id(self, count, start, ids, rng, **kwargs):
            return list(range(self.window_start, self.window_start + count)), True, 1

        def _crop_resize_if_necessary(
            self,
            image,
            depthmap,
            intrinsics,
            resolution,
            rng=None,
            info=None,
            track=None,
            track_valid_mask=None,
            allow_random_transpose=False,
        ):
            # The input trajectory grid is anchored to query pixels across all views.
            # Use a full-frame resize so changing future camera poses cannot shift it.
            width, height = resolution
            raw_h, raw_w = depthmap.shape[:2]
            if track.shape[:2] != (raw_h, raw_w):
                raise ValueError("Unexpected Syn4D track geometry shape")
            return (
                cv2.resize(
                    np.asarray(image), (width, height), interpolation=cv2.INTER_AREA
                ),
                cv2.resize(depthmap, (width, height), interpolation=cv2.INTER_NEAREST),
                intrinsics.copy(),
                cv2.resize(track, (width, height), interpolation=cv2.INTER_NEAREST),
                cv2.resize(
                    track_valid_mask.astype(np.uint8),
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool),
            )

    scenes = sorted(
        path.name
        for path in (args.input / "mp4").iterdir()
        if path.is_dir()
        and path.name not in ("castle", "village")
        and (args.input / path.name).is_dir()
    )
    if args.scenes:
        unavailable = set(args.scenes) - set(scenes)
        if unavailable:
            raise ValueError(
                f"Unavailable Syn4D training scenes: {sorted(unavailable)}"
            )
        scenes = args.scenes
    if not scenes:
        raise FileNotFoundError(
            "Extract the stride-5 training scenes next to their mp4 directory"
        )
    resolution = (640, 360), 33
    loader = ConsecutiveWindows(
        split="train",
        allow_repeat=False,
        dataset_root=str(args.input.resolve()),
        metadata_root=str(args.syn4d_metadata.resolve()),
        fallback_metadata_root="",
        scene_name_list=scenes,
        track_query_idx=0,
        strides=[1],
        rgb_source="mp4",
        tracking_format="safetensor",
        aug_crop=0,
        resolution=[resolution],
        transform=ImgNorm,
        min_interval=1,
        max_interval=1,
        is_filter_dynamic=False,
    )
    if not loader.annotation_paths:
        raise ValueError("The upstream reader found no Syn4D training clips")
    paths = sorted(enumerate(loader.annotation_paths), key=lambda item: item[1])
    for index, path in partition(paths, args):
        source_id = (
            f'{Path(path).parents[2].name}/{Path(path).stem.removesuffix("_camera")}'
        )
        for query in range(0, len(loader.full_idxs[index]) - 32, 10):
            loader.window_start = query
            views = loader._get_views(index, resolution, np.random.default_rng(125))
            if len(views) != 33:
                raise ValueError(
                    f"Incomplete Syn4D track window {source_id} at {query}"
                )
            valid = np.logical_and.reduce([view["track_valid_mask"] for view in views])
            y, x = np.where(valid)
            xyz = []
            for view in views:
                points, pose = view["track"][valid], view["camera_pose"]
                xyz.append(points @ pose[:3, :3].T + pose[:3, 3])
            yield Window(
                source_id,
                query,
                0,
                np.asarray(views[0]["img"]),
                np.stack((x, y), axis=1),
                np.stack(xyz, axis=1),
            )


def windows(args):
    if not args.input.exists():
        raise FileNotFoundError(args.input)
    if args.format == "windows":
        return load_windows(args)
    if args.source == "im2flow2act":
        raise ValueError(
            "Run the Im2Flow2Act replay exporter, then pass --format windows"
        )
    return {"robocasa": robocasa, "synthverse": synthverse, "syn4d": syn4d}[
        args.source
    ](args)


def asset_arguments(parser):
    parser.add_argument(
        "--robocasa-assets", type=Path, default=os.environ.get("ROBOCASA_ASSETS")
    )
    parser.add_argument(
        "--robosuite-assets", type=Path, default=os.environ.get("ROBOSUITE_ASSETS")
    )
    parser.add_argument(
        "--robocasa-cache",
        type=Path,
        help="Optionally reuse or keep intermediate RoboCasa WAM caches",
    )
