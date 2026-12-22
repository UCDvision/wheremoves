"""Build the MolmoMotion subset of Stereo4D used in Table 3."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from itertools import islice
import json
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
from scipy.interpolate import CubicSpline

from .data import artifact, sha256_file

INDEX_REPO = "allenai/molmo-motion-1m"
INDEX_REVISION = "c3dec07d796ddeccdc8f5a35bf4920b3ee044feb"
INDEX_PATH = "stereo4d/track_index/stereo4d_track_index.json"
INDEX_SHA256 = "9fd471ec5b08e82c10f9da1c78436971ab9cab16c8feb09026aac258cac86a7b"
PROTOCOL = "molmomotion-" + INDEX_REVISION[:12]
FRAMES = 33


def query_frame(row):
    starts = (
        int(start)
        for intervals in row["clips_by_object"].values()
        for start, _ in intervals
    )
    if row["split"] != "test" or row["num_frames"] < FRAMES:
        raise ValueError(f"Invalid Stereo4D test window: {row['file']}")
    return min(max(0, min(starts, default=0)), row["num_frames"] - FRAMES)


def project(world, poses):
    """Left rectified camera, 512 pixels with a 60-degree field of view."""
    rotation = poses[:, :, :3].transpose(0, 2, 1)
    translation = -rotation @ poses[:, :, 3:]
    extrinsics = np.concatenate((rotation, translation), axis=2)
    points = np.ones((len(poses), len(world), 4), dtype=np.float64)
    points[:, :, :3] = world.transpose(1, 0, 2)
    camera = points @ extrinsics.transpose(0, 2, 1)
    focal = 256 / np.tan(np.radians(30))
    intrinsics = np.array([[focal, 0, 256], [0, focal, 256], [0, 0, 1]])
    uvz = camera @ intrinsics.T
    with np.errstate(invalid="ignore", divide="ignore"):
        uv = uvz[:, :, :2] / uvz[:, :, 2:]
    visible = (camera[:, :, 2] > 1e-6) & ((uv >= 0) & (uv < 512)).all(2)
    return uv.astype(np.float16), visible


def reconstruct(path, row, entry):
    """Apply the MolmoMotion index before projecting or deduplicating query points.

    Reproduce the coordinate and precision conventions described at
    https://huggingface.co/datasets/allenai/molmo-motion-1m/tree/main/stereo4d
    """
    query = query_frame(row)
    objects = entry["objects"]
    ids = [i for key in sorted(objects) for i in objects[key]]
    with np.load(path, allow_pickle=False) as raw:
        poses = raw["camera2world"].astype(np.float64)
        bounds = np.r_[0, raw["track_lengths"].astype(np.int64).cumsum()]
        times = raw["track_indices"]
        xyz = raw["track_coordinates"]
    if (
        entry["split"] != "test"
        or len(poses) != row["num_frames"]
        or bounds[-1] != len(times)
        or len(times) != len(xyz)
    ):
        raise ValueError(f"Stereo4D source mismatch for {row['file']}")
    world = np.full((len(ids), len(poses), 3), np.nan, dtype=np.float32)
    for i, track in enumerate(ids):
        span = slice(bounds[track], bounds[track + 1])
        world[i, times[span]] = xyz[span]

    window = slice(query, query + FRAMES)
    uv, in_frame = project(world[:, window], poses[window])
    # Pixel coordinates are rounded to float16 before the 512 -> 256 resize.
    xy = np.floor(uv[0].astype(np.float32) / 2)
    valid = np.flatnonzero(in_frame[0] & ((xy >= 0) & (xy < 256)).all(1))
    _, first = np.unique(xy[valid, 1] * 256 + xy[valid, 0], return_index=True)
    keep = valid[np.sort(first)]
    # Spline anchors use frame-zero camera coordinates as the world origin.
    # Interpolated samples can supply center motion but never target visibility.
    origin = poses[0, :, 3].astype(np.float32)
    anchors = (world[keep] - origin).astype(np.float16).astype(np.float32)
    observed = np.isfinite(anchors).all(2)
    tracks = anchors[:, window].copy()
    frames = np.arange(query, query + FRAMES)
    for i in np.flatnonzero(~observed[:, window].all(1)):
        t = np.flatnonzero(observed[i])
        if len(t) == 1:
            tracks[i] = anchors[i, t[0]]
        else:
            missing = ~observed[i, window]
            curve = CubicSpline(t, anchors[i, t], bc_type="natural")
            tracks[i, missing] = curve(frames[missing].clip(t[0], t[-1]))
    tracks = tracks.astype(np.float16).astype(np.float32)
    visibility = in_frame[:, keep].T & observed[:, window] & np.isfinite(tracks).all(2)
    moving = (
        visibility[:, 0]
        & visibility[:, -1]
        & (np.linalg.norm(tracks[:, -1] - tracks[:, 0], axis=1) > 0.005)
    )
    return dict(
        xy=xy[keep].astype(np.int64),
        tracks=tracks,
        visibility=visibility,
        moving=moving,
    )


class Stereo4D:
    def __init__(self, root, *, npz_root=None, track_index=None):
        if root is None:
            from huggingface_hub.constants import HF_HOME

            root = Path(HF_HOME) / "wheremoves"
        self.cache = root / "zero_shot" / "stereo4d" / PROTOCOL
        self.npz_root = npz_root
        self.track_index = track_index

    @cached_property
    def index(self):
        path = self.track_index or artifact(
            INDEX_REPO, INDEX_PATH, revision=INDEX_REVISION, dataset=True
        )
        if sha256_file(path) != INDEX_SHA256:
            raise ValueError(f"Unexpected MolmoMotion track index: {path}")
        return json.loads(path.read_text(encoding="utf-8"))["clips"]

    def prepare(self, row):
        name = row["file"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+_[0-9]+", name):
            raise ValueError(f"Invalid Stereo4D clip ID: {name}")
        output = self.cache / f"{name}_q{query_frame(row)}.npz"
        if output.is_file():
            return output
        entry = self.index[name]
        if self.npz_root is not None:
            data = reconstruct(self.npz_root / f"{name}.npz", row, entry)
        else:
            with TemporaryDirectory() as directory:
                path = Path(directory) / f"{name}.npz"
                url = f"https://storage.googleapis.com/stereo4d/test/{name}.npz"
                subprocess.run(
                    ["curl", "-fsSL", "--retry", "5", "--output", str(path), url],
                    check=True,
                )
                data = reconstruct(path, row, entry)
        self.cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.cache, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                np.savez_compressed(stream, **data)
                stream.flush()
                temporary.replace(output)
            finally:
                temporary.unlink(missing_ok=True)
        return output

    def tracks(self, metadata):
        row = metadata["source"]
        if metadata["query"] != query_frame(row):
            raise ValueError(
                f"Query image and MolmoMotion frame differ for {row['file']}"
            )
        with np.load(self.prepare(row), allow_pickle=False) as data:
            return dict(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument(
        "--npz-root",
        type=Path,
        help="Local Stereo4D test directory containing <clip>.npz",
    )
    parser.add_argument(
        "--track-index", type=Path, help="Local MolmoMotion stereo4d_track_index.json"
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Use positive worker and window counts")
    dataset = Stereo4D(
        args.dataset_root, npz_root=args.npz_root, track_index=args.track_index
    )
    manifest = args.dataset_root / "zero_shot/stereo4d/windows.jsonl"
    with manifest.open(encoding="utf-8") as stream:
        rows = list(islice(map(json.loads, stream), args.limit))
    if not rows:
        parser.error("No Stereo4D inputs in the manifest")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for count, _ in enumerate(pool.map(dataset.prepare, rows), 1):
            if count % 50 == 0 or count == len(rows):
                print(f"Prepared {count}/{len(rows)} MolmoMotion windows", flush=True)


if __name__ == "__main__":
    main()
