"""Train WhereMoves from the released training shards and exhaustive epoch plans."""

import argparse
from collections import OrderedDict
from contextlib import nullcontext
from io import BytesIO
import gzip
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image
from safetensors.torch import save_file
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from .robocasa.datasets import seed_for
from .robocasa.train import distributed, save, text_features
from .selector import FilteredDINOv3PointSelector, MixedLanguagePointSelector
from .selector_losses import (
    dense_loss_packed,
    fast_filtered_plan,
    matched_regression_loss,
)

SOURCES = ("robocasa", "syn4d", "synthverse", "im2flow2act")


def infonce_weight(step):
    """Contrastive loss schedule from Appendix A.4.1."""
    start, end = 6_250, 10_000
    return 0.2 * min(1.0, max(0.0, (step - start) / (end - start)))


class Shards:
    def __init__(self, root):
        self.root = root
        self.handles = OrderedDict()

    def shard(self, source, index):
        path = self.root / "train" / source / "shards" / f"{index:05d}.tar"
        if path not in self.handles:
            self.handles[path] = tarfile.open(path, mode="r:")
            if len(self.handles) > 8:
                _, archive = self.handles.popitem(last=False)
                archive.close()
        self.handles.move_to_end(path)
        return self.handles[path]

    def get(self, source, index, k, seed, *, use_text, contrastive):
        archive = self.shard(source, index // 2048)
        key = f"q{index:09d}"
        with archive.extractfile(key + ".png") as stream, Image.open(stream) as image:
            rgb = np.asarray(image.convert("RGB"))
        with archive.extractfile(key + ".npz") as stream, np.load(
            BytesIO(stream.read()), allow_pickle=False
        ) as data:
            labels, xy = (
                data[f"assignment_{k}"],
                data[f"medoid_xy_{k}"].astype(np.float32),
            )
        h, w = labels.shape
        rng = np.random.default_rng(seed)
        if rng.random() < 0.5:
            rgb, labels = rgb[:, ::-1], labels[:, ::-1]
            xy[:, 0] = w - 1 - xy[:, 0]
        image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255
        image = (image * float(rng.uniform(0.9, 1.1))).clamp(0, 1)
        avg = image.mean((1, 2), keepdim=True)
        image = ((image - avg) * float(rng.uniform(0.9, 1.1)) + avg).clamp(0, 1)
        image = (
            image - image.new_tensor([0.485, 0.456, 0.406])[:, None, None]
        ) / image.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        top = 4 if source == "syn4d" else 0
        bottom, right = (-h) % 16 - top, (-w) % 16
        image = F.pad(image, (0, right, top, bottom))
        padded = np.pad(labels, ((top, bottom), (0, right)), constant_values=-2)
        plan = (
            tuple(
                torch.from_numpy(array) for array in fast_filtered_plan(padded, k, rng)
            )
            if contrastive
            else None
        )
        identity = None
        if use_text:
            with archive.extractfile(key + ".json") as stream:
                identity = json.load(stream)["source_id"]
        return image, torch.from_numpy(xy), (h, w), plan, identity

    def example(self, source, shard, k):
        archive = self.shard(source, shard)
        for member in archive.getmembers():
            if member.name.endswith(".npz"):
                with archive.extractfile(member) as stream, np.load(
                    BytesIO(stream.read()), allow_pickle=False
                ) as arrays:
                    if f"assignment_{k}" in arrays:
                        return int(member.name[1:-4])
        raise ValueError(f"No examples at K={k} in {source} shard {shard}")


class Epochs:
    def __init__(self, root):
        train = root / "train"
        summary = json.loads((train / "epoch_summary.json").read_text())
        self.ranks = summary["world_size"]
        self.ids = [
            np.load(
                train / "epoch_plan" / f"epoch_{epoch['epoch']}_ids.npy", mmap_mode="r"
            )
            for epoch in summary["epochs"]
        ]
        self.spec = [
            np.load(
                train / "epoch_plan" / f"epoch_{epoch['epoch']}_spec.npy", mmap_mode="r"
            )
            for epoch in summary["epochs"]
        ]
        self.ends = np.cumsum([epoch["optimizer_steps"] for epoch in summary["epochs"]])
        self.total = int(self.ends[-1])

    def step(self, step):
        epoch = int(np.searchsorted(self.ends, step, side="right"))
        index = (step - (self.ends[epoch - 1] if epoch else 0)) * self.ranks
        end = index + self.ranks
        rows = self.ids[epoch][index:end]
        spec = self.spec[epoch][index:end]
        if not len(spec):
            raise ValueError(f"Plan is empty at step {step}")
        jobs = [
            (SOURCES[dataset], int(k), row[row >= 0].tolist(), epoch)
            for (dataset, k, _), row in zip(spec, rows)
        ]
        for _ in range(self.ranks - len(jobs)):
            jobs.append((jobs[0][0], jobs[0][1], [], epoch))
        return jobs


def run_batch(network, records, k, device, weight, captions, text):
    images, xy, shapes, plans, identities = zip(*records)
    h, w = shapes[0]
    if any(shape != (h, w) for shape in shapes):
        raise ValueError("Expected one resolution per rank batch")
    rgb = torch.stack(images).to(device)
    xy = torch.stack(xy).to(device)
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        if text is None:
            y, x, dense, points = network(rgb, k)
        else:
            masked = (np.zeros((77, 512), dtype=np.float32), np.zeros(77, dtype=bool))
            tokens, valid = zip(
                *(text.get(captions.get(key), masked) for key in identities)
            )
            y, x, dense, points = network(
                rgb,
                k,
                torch.as_tensor(np.stack(tokens), device=device),
                torch.as_tensor(np.stack(valid), device=device),
            )
    regression = matched_regression_loss(
        y.float(), x.float(), xy, h, w, beta=0.05, loss_weight=10.0
    )
    if weight:
        matching = torch.cat(
            (
                regression["assignments"],
                torch.full((len(records), 1), k, device=device),
            ),
            dim=1,
        )
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            contrastive = dense_loss_packed(dense, points, matching, plans)
    else:
        contrastive = (dense.float().sum() + points.float().sum()) * 0
    return regression["loss"] + weight * contrastive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--microbatch", type=int, default=32)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--scratch-vision", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Train one example from the first RoboCasa shard",
    )
    parser.add_argument(
        "--captions",
        type=Path,
        help="Optional source_id to instruction JSON for language conditioning",
    )
    parser.add_argument("--clip-weights", default="ViT-B/32")
    parser.add_argument(
        "--language",
        action="store_true",
        help="Use the released RoboCasa and Im2Flow2Act captions",
    )
    args = parser.parse_args()
    if min(args.microbatch, args.save_every) < 1:
        parser.error("Microbatch and checkpoint interval must be positive")
    rank, count, device = distributed(args.device)
    try:
        shards = Shards(args.dataset_root)
        epochs = None if args.smoke else Epochs(args.dataset_root)
        ranks = epochs.ranks if epochs else 1
        if ranks % count:
            parser.error(f"Use a world size that divides {ranks}")
        total = epochs.total if epochs else 1
        stop = args.steps if args.steps is not None else total
        language = args.language or args.captions is not None
        if args.captions:
            captions = json.loads(args.captions.read_text())
        elif language:
            path = Path(__file__).parent / "robocasa/cohorts/selector_captions.json.gz"
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                captions = json.load(stream)
        else:
            captions = {}
        text = (
            text_features(captions.values(), args.clip_weights, device)
            if language
            else None
        )
        torch.manual_seed(125)
        cls = MixedLanguagePointSelector if language else FilteredDINOv3PointSelector
        model = cls(activation_checkpointing=not args.smoke)
        checkpoint = (
            torch.load(args.resume, map_location="cpu", weights_only=True)
            if args.resume
            else None
        )
        start = int(checkpoint["step"]) if checkpoint else 0
        if not 0 <= start < stop <= total:
            parser.error("Target step must exceed the start and fit the epoch plan")
        if checkpoint:
            model.load_state_dict(checkpoint["model"], strict=True)
        elif not args.scratch_vision:
            import timm

            pretrained = timm.create_model(
                "vit_small_patch16_dinov3.lvd1689m",
                pretrained=True,
                img_size=128,
                dynamic_img_size=True,
            )
            model.encoder.load_state_dict(pretrained.state_dict(), strict=True)
            del pretrained
        model.to(device).train()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.05
        )
        if checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        network = (
            DistributedDataParallel(
                model, device_ids=[device.index] if device.type == "cuda" else None
            )
            if count > 1
            else model
        )
        args.output.mkdir(parents=True, exist_ok=True)
        for step in range(start, stop):
            jobs = (
                epochs.step(step)
                if epochs
                else [("robocasa", 4, [shards.example("robocasa", 0, 4)], 0)]
            )
            global_count = sum(len(ids) for _, _, ids, _ in jobs)
            local_jobs = [
                (logical, jobs[logical]) for logical in range(rank, ranks, count)
            ]
            fallback = next(job for job in jobs if job[2])
            weight = 0.2 if args.smoke else infonce_weight(step + 1)
            lr = (
                1e-4 * min(1.0, (step + 1) / 1250)
                if step < 1250
                else 1e-4 - 5e-5 * (step - 1250) / (total - 1250)
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            running = 0.0
            for index, (logical, (source, k, ids, epoch)) in enumerate(local_jobs):
                real = bool(ids)
                if not real:
                    source, k, ids, epoch = fallback
                    ids = ids[:1]
                starts = list(range(0, len(ids), args.microbatch))
                for chunk, offset in enumerate(starts):
                    samples = ids[offset : offset + args.microbatch]
                    records = [
                        shards.get(
                            source,
                            ident,
                            k,
                            seed_for(125, epoch, source, k, ident, logical),
                            use_text=text is not None,
                            contrastive=weight > 0,
                        )
                        for ident in samples
                    ]
                    last = index == len(local_jobs) - 1 and chunk == len(starts) - 1
                    sync = (
                        network.no_sync() if count > 1 and not last else nullcontext()
                    )
                    with sync:
                        loss = run_batch(
                            network, records, k, device, weight, captions, text
                        )
                        (loss * (count * len(samples) * real / global_count)).backward()
                    running += float(loss.detach()) * len(samples) * real
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            if rank == 0 and (step % 100 == 0 or step + 1 == stop):
                print(
                    f"step={step+1} infonce_weight={weight:.6f} "
                    f"local_loss_sum={running:.5f} global_labels={global_count}",
                    flush=True,
                )
            if rank == 0 and ((step + 1) % args.save_every == 0 or step + 1 == stop):
                save(
                    args.output / "last.pt",
                    dict(
                        step=step + 1,
                        model=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                    ),
                )
                temporary = args.output / ".model.safetensors.tmp"
                save_file(
                    {
                        name: value.detach().cpu().contiguous()
                        for name, value in model.state_dict().items()
                    },
                    temporary,
                )
                temporary.replace(args.output / "model.safetensors")
    finally:
        if count > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
