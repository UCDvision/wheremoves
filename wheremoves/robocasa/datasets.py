"""Episode caches and task-balanced training draws for the WAM and policy."""

from collections import OrderedDict
import hashlib

import h5py
import numpy as np
from torch.utils.data import Dataset, Sampler

from .prepare import AUDIT, PROPRIO, VIEWS, cache_path, transform

WAM_K = (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)


def seed_for(*parts):
    digest = hashlib.sha256("/".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "little")


def point_sample(valid, moving, k, rng):
    pool = np.flatnonzero(valid)
    if not len(pool):
        return np.zeros(k, dtype=int), np.zeros(k, dtype=bool)
    weight = np.full(len(pool), 0.5 / len(pool))
    active = moving[pool]
    if active.any():
        weight[active] += 0.5 / active.sum()
    return rng.choice(pool, k, replace=len(pool) < k, p=weight / weight.sum()), np.ones(
        k, dtype=bool
    )


def policy_points(moving, rng):
    pool = np.flatnonzero(moving)
    selected = np.full(768, -1, dtype=np.int64)
    if not len(pool):
        return selected
    for view in range(3):
        left, right = view * 16384, (view + 1) * 16384
        candidates = pool[(pool >= left) & (pool < right)]
        count = min(256, len(candidates))
        selected[view * 256 : view * 256 + count] = rng.choice(
            candidates, count, replace=False
        )
    holes = np.flatnonzero(selected < 0)
    unused = np.setdiff1d(pool, selected)
    count = min(len(holes), len(unused))
    selected[holes[:count]] = rng.choice(unused, count, replace=False)
    selected[holes[count:]] = rng.choice(pool, len(holes) - count, replace=True)
    return selected


def trajectories(positions, rotations, geoms, local):
    future = np.minimum(np.arange(1, 33), len(positions) - 1)
    current = transform(local, geoms, positions[0], rotations[0])
    world = np.einsum("tnij,nj->tni", rotations[future[:, None], geoms[None]], local)
    world += positions[future[:, None], geoms[None]]
    return current, world.transpose(1, 0, 2)


class Episodes(Dataset):
    def __init__(self, root, component, rows, text=None):
        if not rows:
            raise ValueError("No training demonstrations selected")
        self.rows = rows
        self.paths = [cache_path(root, component, row) for row in rows]
        self.component = component
        self.text = text
        self.instructions = []
        groups = {}
        for index, (path, row) in enumerate(zip(self.paths, rows)):
            groups.setdefault(row["task"], []).append(index)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Prepare the requested training cohort first: {path}"
                )
            if component == "wam":
                with h5py.File(path, "r") as episode:
                    self.instructions.append(str(episode.attrs["instruction"]))
        names = sorted(groups) if component == "wam" else list(groups)
        self.groups = []
        for name in names:
            indices = np.asarray(groups[name])
            field = "queries" if component == "wam" else "frames"
            count = np.array([int(rows[index][field]) for index in indices])
            self.groups.append((indices, count, np.cumsum(count)))
        self.open_files = OrderedDict()

    def __len__(self):
        return sum(int(ends[-1]) for _, _, ends in self.groups)

    def __getstate__(self):
        return dict(self.__dict__, open_files=OrderedDict())

    def file(self, index):
        if index not in self.open_files:
            self.open_files[index] = h5py.File(self.paths[index], "r")
            if len(self.open_files) > 12:
                _, handle = self.open_files.popitem(last=False)
                handle.close()
        self.open_files.move_to_end(index)
        return self.open_files[index]

    def draw_wam(self, rng):
        indices, counts, _ = self.groups[rng.integers(len(self.groups))]
        local_index = int(rng.choice(len(indices), p=counts / counts.sum()))
        return int(indices[local_index]), int(rng.integers(counts[local_index]))

    def __getitem__(self, key):
        if self.component == "wam":
            index, query, k, seed = key
            return self.wam_item(index, query, k, np.random.default_rng(seed))
        seed, draw = key
        rng = np.random.default_rng(np.random.SeedSequence([seed, draw]))
        indices, _, counts = self.groups[rng.integers(len(self.groups))]
        frame = int(rng.integers(counts[-1]))
        position = int(np.searchsorted(counts, frame, side="right"))
        return self.policy_item(
            indices[position], frame - (counts[position - 1] if position else 0), rng
        )

    def wam_item(self, index, query, k, rng):
        f = self.file(index)
        t = int(f["queries"][query])
        stop = min(t + 33, len(f["geom_xpos"]))
        geom, local, moving = (
            f["geom_id"][query],
            f["local_xyz"][query],
            f["moving"][query],
        )
        positions, rotations = f["geom_xpos"][t:stop], f["geom_xmat"][t:stop]
        base = f["base_rotation"][t]
        history = f["proprio"][max(0, t - 1) : t + 1]
        if not t:
            history = np.repeat(history, 2, axis=0)
        samples = [
            point_sample(geom[c].ravel() >= 0, moving[c].ravel(), k, rng)
            for c in range(3)
        ]
        chosen = np.stack([ids for ids, _ in samples])
        valid = np.concatenate([mask for _, mask in samples])
        u, v = chosen % 128, chosen // 128
        c = np.arange(3)[:, None]
        ids = np.maximum(geom[c, v, u].ravel(), 0)
        init, world = trajectories(
            positions, rotations, ids, local[c, v, u].reshape(-1, 3)
        )
        initial = (init - history[-1, :3]) @ base / 0.25
        displacement = ((world - init[:, None]) @ base) / 0.05
        initial[~valid] = 0
        displacement[~valid] = 0
        scene_valid = geom >= 0
        scene = (
            (
                transform(local, np.maximum(geom, 0), positions[0], rotations[0])
                - history[-1, :3]
            )
            @ base
            / 0.25
        )
        scene[~scene_valid] = 0
        text, text_valid = self.text[self.instructions[index]]
        return dict(
            images=f["images"][query].transpose(0, 1, 4, 2, 3),
            proprio=history,
            uv=np.column_stack((u.ravel(), v.ravel())).astype(np.float32) / 127 * 2 - 1,
            initial=initial,
            displacement=displacement,
            camera=np.repeat(np.arange(3), k),
            valid=valid,
            base_rotation=base,
            scene_dense_xyz=scene,
            scene_dense_valid=scene_valid,
            text=text,
            text_valid=text_valid,
        )

    def policy_item(self, index, t, rng):
        f = self.file(index)
        stop = min(t + 33, len(f["geom_xpos"]))
        selection = policy_points(f["moving"][t], rng)
        valid = selection >= 0
        selection = np.maximum(selection, 0)
        ids = np.maximum(f["geom_id"][0].ravel()[selection], 0)
        points = f["local_xyz"][0].reshape(-1, 3)[selection]
        current, world = trajectories(
            f["geom_xpos"][t:stop], f["geom_xmat"][t:stop], ids, points
        )
        rgb = f["images"][max(t - 1, 0) : t + 1]
        prop = f["proprio"][max(t - 1, 0) : t + 1]
        if not t:
            rgb, prop = np.repeat(rgb, 2, axis=0), np.repeat(prop, 2, axis=0)
        action = f["action"][t:stop]
        action = action[np.minimum(np.arange(32), len(action) - 1)]
        base = f["base_rotation"][t]
        subgoals = np.concatenate(
            (
                (((current - prop[-1, :3]) @ base) / 0.25)[:, None],
                ((world - current[:, None]) @ base) / 0.05,
            ),
            axis=1,
        )
        subgoals[~valid] = 0
        observations = {key: rgb[:, view] for view, key in enumerate(VIEWS)}
        observations.update(zip(PROPRIO, np.split(prop, (3, 7), axis=1)))
        return dict(
            obs=observations, action=action, track_valid=valid, subgoals=subgoals
        )


class TrainingBatches(Sampler):
    def __init__(
        self, dataset, seed, rank, start, stop, microbatch, accumulation, world, ks
    ):
        self.dataset, self.seed, self.rank = dataset, seed, rank
        self.start, self.stop, self.microbatch = start, stop, microbatch
        self.accumulation, self.world, self.ks = accumulation, world, ks

    def __len__(self):
        return (self.stop - self.start) * self.accumulation

    def __iter__(self):
        for step in range(self.start, self.stop):
            if self.dataset.component == "policy":
                first = (step * self.world + self.rank) * self.microbatch
                yield [(self.seed, first + i) for i in range(self.microbatch)]
                continue
            rng = np.random.default_rng(seed_for(self.seed, step, self.rank, "batch"))
            schedule = np.random.default_rng(
                seed_for(self.seed, step, "shared", "mixed_k")
            )
            for micro, k in enumerate(
                schedule.choice(self.ks, self.accumulation, replace=False)
            ):
                yield [
                    (
                        *self.dataset.draw_wam(rng),
                        int(k),
                        seed_for(self.seed, step, self.rank, micro, row),
                    )
                    for row in range(self.microbatch)
                ]


def fit_normalizer(paths):
    from oat.model.common.normalizer import (
        LinearNormalizer,
        SingleFieldLinearNormalizer,
    )

    low = {name: [] for name in ("action", *PROPRIO)}
    hist = np.zeros((3, 3, 256), dtype=np.int64)
    for path in paths:
        with h5py.File(path, "r") as episode:
            low["action"].append(episode["action"][:])
            for key, value in zip(
                PROPRIO, np.split(episode["proprio"][:], (3, 7), axis=-1)
            ):
                low[key].append(value)
            hist += episode["rgb_histogram"][:]
    normalizer = LinearNormalizer()
    normalizer.fit(
        {key: np.concatenate(values) for key, values in low.items()}, mode="limits"
    )
    levels = np.arange(256)
    for view, key in enumerate(AUDIT["cameras"]):
        h = hist[view]
        count = h.sum(axis=1)
        mean = (h * levels).sum(axis=1) / count
        variance = (h * (levels - mean[:, None]) ** 2).sum(axis=1) / (count - 1)
        minimum = np.array(
            [np.flatnonzero(channel)[0] for channel in h], dtype=np.float32
        )
        maximum = np.array(
            [np.flatnonzero(channel)[-1] for channel in h], dtype=np.float32
        )
        span = maximum - minimum
        ignored = span < 1e-4
        scale = 2 / np.where(ignored, 2, span)
        offset = np.where(ignored, -minimum, -1 - scale * minimum)
        normalizer[key] = SingleFieldLinearNormalizer.create_manual(
            scale,
            offset,
            dict(
                min=minimum,
                max=maximum,
                mean=mean.astype(np.float32),
                std=np.sqrt(variance).astype(np.float32),
            ),
        )
    return normalizer.requires_grad_(False)


def move(value, device):
    return (
        {key: move(item, device) for key, item in value.items()}
        if isinstance(value, dict)
        else value.to(device)
    )
