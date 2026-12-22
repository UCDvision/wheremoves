"""Read released evaluation windows from WebDataset TAR shards."""

import hashlib
from io import BytesIO
from itertools import groupby
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image

DATASET_REPO = "reachomk/wheremoves-data"
MODEL_REPO = "reachomk/wheremoves-models"
DATASET_REVISION = "e9135ddf8009a5b20ba73aeb83beab592d0c45b0"
MODEL_REVISION = "277b561edf211bd5d1c587f8fb5fa4a4a407ca94"
IN_DISTRIBUTION = ("im2flow2act", "robocasa", "syn4d", "synthverse")
ZERO_SHOT = ("cmu_panoptic", "libero", "stereo4d", "tapvid_rgb_stacking")
PAPER_K = (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact(repo, filename, *, root=None, revision=None, dataset=False):
    """Use a local mirror when supplied, otherwise use the Hugging Face cache."""
    if root is not None:
        path = Path(root) / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    from huggingface_hub import hf_hub_download

    revision = revision or (DATASET_REVISION if dataset else MODEL_REVISION)

    return Path(
        hf_hub_download(
            repo,
            filename,
            revision=revision,
            repo_type="dataset" if dataset else "model",
        )
    )


def read_cohort(path):
    cohort = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            key = item["id"]
            if key in cohort:
                raise ValueError(f"Duplicate evaluation window: {key}")
            cohort[key] = frozenset(item["scored_ks"])
    return cohort


def shards(directory, dataset, *, shard_indices=None, root=None, revision=None):
    prefix = f"{directory}/{dataset}/shards"
    revision = revision or DATASET_REVISION
    if shard_indices is not None:
        names = [f"{prefix}/{index:05d}.tar" for index in shard_indices]
    elif root is not None:
        names = [
            str(path.relative_to(root))
            for path in sorted((Path(root) / prefix).glob("*.tar"))
        ]
    else:
        from huggingface_hub import HfApi

        files = HfApi().list_repo_tree(
            DATASET_REPO, path_in_repo=prefix, repo_type="dataset", revision=revision
        )
        names = sorted(item.path for item in files if item.path.endswith(".tar"))
    if not names:
        raise ValueError(f"No evaluation shards in {prefix}")
    for name in names:
        yield artifact(DATASET_REPO, name, root=root, revision=revision, dataset=True)


def windows(path, *, tracks_for=None):
    """Read query images, optionally sourcing tracks from a different annotation set."""
    with tarfile.open(path, mode="r|*") as archive:
        for stem, members in groupby(
            archive, key=lambda member: Path(member.name).stem
        ):
            record = {}
            for member in members:
                extension = Path(member.name).suffix
                if not member.isfile() or extension in record:
                    raise ValueError(f"Unexpected member {member.name} in {path}")
                if tracks_for is not None and extension == ".npz":
                    record[extension] = None
                    continue
                with archive.extractfile(member) as stream:
                    record[extension] = stream.read()
            if record.keys() != {".json", ".npz", ".png"}:
                raise ValueError(f"Incomplete evaluation window {stem} in {path}")
            metadata = json.loads(record[".json"])
            with Image.open(BytesIO(record[".png"])) as image:
                rgb = np.array(image.convert("RGB"))
            if tracks_for is None:
                with np.load(BytesIO(record[".npz"]), allow_pickle=False) as data:
                    arrays = dict(data)
            else:
                arrays = tracks_for(metadata)
            n, frames, dimensions = arrays["tracks"].shape
            if (
                dimensions not in (2, 3)
                or arrays["xy"].shape != (n, 2)
                or arrays["visibility"].shape != (n, frames)
                or arrays["moving"].shape != (n,)
            ):
                raise ValueError(f"Inconsistent evaluation window {stem} in {path}")
            arrays["xy"] = arrays["xy"].astype(np.int64, copy=False)
            yield metadata, dict(arrays, rgb=rgb)
