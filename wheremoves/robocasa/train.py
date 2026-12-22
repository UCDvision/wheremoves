"""Train the RoboCasa point-trajectory WAM or trajectory-conditioned diffusion policy."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from .datasets import Episodes, TrainingBatches, WAM_K, fit_normalizer, move, seed_for
from .prepare import AUDIT, training_rows
from ..trajectory_wam import TrajectoryWAM

WAM_ARCHITECTURE = dict(
    dim=768,
    depth=6,
    heads=12,
    image_model="vit_small_patch16_dinov3",
    qk_rms_limit=2.0,
    scene_context_points=256,
    scene_patch_size=8,
)
POLICY_ARCHITECTURE = dict(
    embed_dim=512,
    n_layers=12,
    n_heads=8,
    track_latent_dim=512,
    track_tokens=16,
    track_heads=8,
    track_layers=4,
)


def text_features(instructions, weights, device):
    import clip

    model, _ = clip.load(weights, device=device, jit=False)
    model.float().eval().requires_grad_(False)
    text = {}
    unique = sorted(set(instructions))
    with torch.inference_mode():
        for start in range(0, len(unique), 64):
            strings = unique[start : start + 64]
            ids = clip.tokenize(strings, truncate=False).to(device)
            hidden = model.token_embedding(ids) + model.positional_embedding
            hidden = model.ln_final(
                model.transformer(hidden.permute(1, 0, 2)).permute(1, 0, 2)
            )
            valid = (
                torch.arange(ids.shape[1], device=device)[None]
                <= ids.argmax(-1)[:, None]
            )
            text.update(
                zip(
                    strings,
                    zip(hidden.half().float().cpu().numpy(), valid.cpu().numpy()),
                )
            )
    return text


def distributed(device_name):
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(device_name)
    if device.type == "cuda":
        device = torch.device(
            "cuda", local if world > 1 or device.index is None else device.index
        )
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    return rank, world, device


def make_model(component, data, params, args, resume, device):
    if component == "wam":
        model = TrajectoryWAM(**params)
        model.checkpoint_blocks = True
        if args.dino_weights:
            raw = torch.load(args.dino_weights, map_location="cpu", weights_only=True)
            model.image_encoder.load_state_dict(raw.get("model", raw))
        elif not args.scratch_vision and not resume:
            import timm

            model.image_encoder = timm.create_model(
                "vit_small_patch16_dinov3.lvd1689m",
                pretrained=True,
                img_size=128,
                dynamic_img_size=True,
            )
        if resume:
            model.load_state_dict(resume["model"])
        model.to(device)
        backbone = list(model.image_encoder.parameters())
        ids = {id(parameter) for parameter in backbone}
        heads = [
            parameter for parameter in model.parameters() if id(parameter) not in ids
        ]
        optimizer = torch.optim.AdamW(
            [{"params": backbone, "lr": 1e-5}, {"params": heads, "lr": 1e-4}],
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.01,
        )
    else:
        from ..action_policy import PerViewSubgoalPolicy

        model = PerViewSubgoalPolicy(
            AUDIT, vision_pretrained=not args.scratch_vision and not resume, **params
        )
        # Initialize normalization fields before strict restoration creates the optimizer state.
        if not resume:
            model.set_normalizer(fit_normalizer(data.paths))
        else:
            model.load_state_dict(resume["model"])
        model.to(device)
        optimizer = model.get_optimizer(
            observation_lr=1e-5, denoiser_lr=5e-5, track_lr=5e-5
        )
    return model, optimizer


def learning_scale(component, step, warmup, schedule):
    if component == "policy":
        return min((step - 1) / max(warmup, 1), 1.0) if warmup else 1.0
    cosine = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min((step - 1) / schedule, 1.0)))
    return min(step / max(warmup, 1), 1.0) * cosine


def wam_loss(prediction, batch):
    valid = batch["valid"]
    errors = (prediction.float() - batch["displacement"]).square().mean(dim=(-2, -1))
    return ((errors * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1)).mean()


def save(path, payload):
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=("wam", "policy"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument(
        "--microbatch", type=int, help="Examples per rank and microbatch"
    )
    parser.add_argument("--accumulation", type=int)
    parser.add_argument("--ks", type=int, nargs="+", default=WAM_K)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--clip-weights", default="ViT-B/32")
    parser.add_argument(
        "--dino-weights",
        type=Path,
        help="Optional original DINOv3 backbone state dictionary",
    )
    parser.add_argument(
        "--scratch-vision",
        action="store_true",
        help="Disable vision initialization for smoke tests",
    )
    parser.add_argument("--resume", type=Path, help="Resume from last.pt")
    parser.add_argument(
        "--small", action="store_true", help="Use a reduced-width model for smoke tests"
    )
    args = parser.parse_args()
    wam = args.component == "wam"
    rank, world, device = distributed(args.device)
    try:
        steps = args.steps if args.steps is not None else (100000 if wam else 50000)
        batch = (
            args.microbatch
            if args.microbatch is not None
            else (8 if wam else 256 // world)
        )
        accumulation = (
            args.accumulation if args.accumulation is not None else (4 if wam else 1)
        )
        warmup = args.warmup if args.warmup is not None else (2000 if wam else 200)
        if (
            min(steps, batch, accumulation, args.save_every) < 1
            or args.workers < 0
            or warmup < 0
            or not 1 <= accumulation <= len(args.ks)
            or (not wam and accumulation != 1)
            or len(set(args.ks)) != len(args.ks)
            or not set(args.ks) <= set(WAM_K)
            or (args.limit is not None and args.limit < 1)
        ):
            parser.error(
                "Invalid training schedule, batch size, point budgets, or workers"
            )
        rows = training_rows(args.component, args.cohort, args.tasks, args.limit)
        data = Episodes(args.cache, args.component, rows)
        architecture = dict(WAM_ARCHITECTURE if wam else POLICY_ARCHITECTURE)
        if args.small:
            architecture.update(
                **(
                    dict(dim=96, depth=1, heads=4)
                    if wam
                    else dict(
                        embed_dim=64,
                        n_layers=1,
                        n_heads=4,
                        track_latent_dim=64,
                        track_tokens=4,
                        track_heads=4,
                        track_layers=2,
                    )
                )
            )
        torch.manual_seed(args.seed)
        policy = dict(
            component=args.component,
            architecture=architecture,
            observations=AUDIT,
            world=world,
            microbatch=batch,
            accumulation=accumulation,
            seed=args.seed,
            ks=list(args.ks),
            warmup=warmup,
            cohort_sha256=hashlib.sha256(
                json.dumps(rows, sort_keys=True).encode()
            ).hexdigest(),
        )
        resume = (
            torch.load(args.resume, map_location="cpu", weights_only=True)
            if args.resume
            else None
        )
        if resume and any(
            resume["config"][key] != value for key, value in policy.items()
        ):
            raise ValueError("Checkpoint training configuration or cohort differs")
        start = int(resume["step"]) if resume else 0
        if start >= steps:
            raise ValueError("Target step must exceed the checkpoint step")
        if wam:
            data.text = text_features(data.instructions, args.clip_weights, device)
        model, optimizer = make_model(
            args.component, data, architecture, args, resume, device
        )
        averaged = deepcopy(model).eval().requires_grad_(False) if rank == 0 else None
        if averaged is not None and resume:
            averaged.load_state_dict(resume["ema"])
        if not wam and averaged is not None:
            from oat.model.diffusion.ema_model import EMAModel

            policy_ema = EMAModel(averaged, power=0.75)
            policy_ema.optimization_step = start
        if resume:
            optimizer.load_state_dict(resume["optimizer"])
        peaks = [1e-5, 1e-4] if wam else [1e-5, 5e-5, 5e-5]
        sampler = TrainingBatches(
            data, args.seed, rank, start, steps, batch, accumulation, world, args.ks
        )
        loader = DataLoader(
            data,
            batch_sampler=sampler,
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            multiprocessing_context="spawn" if args.workers else None,
        )
        network = (
            DistributedDataParallel(
                model, device_ids=[device.index] if device.type == "cuda" else None
            )
            if world > 1
            else model
        )
        iterator = iter(loader)
        args.output.mkdir(parents=True, exist_ok=True)
        if rank == 0:
            (args.output / "config.json").write_text(
                json.dumps(policy, indent=2) + "\n"
            )
        for step in range(start + 1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            torch.manual_seed(seed_for(args.seed, rank, step) % (2**63 - 1))
            scale = learning_scale(args.component, step, warmup, 300000)
            for group, value in zip(optimizer.param_groups, peaks):
                group["lr"] = value * scale
            total = 0.0
            for micro in range(accumulation):
                sample = move(next(iterator), device)
                sync = (
                    network.no_sync()
                    if world > 1 and micro < accumulation - 1
                    else nullcontext()
                )
                with sync:
                    with torch.autocast(
                        device.type,
                        dtype=torch.bfloat16,
                        enabled=wam and device.type == "cuda",
                    ):
                        loss = (
                            wam_loss(network(sample), sample)
                            if wam
                            else network(sample)
                        )
                    (loss / accumulation).backward()
                total += float(loss.detach()) / accumulation
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            if averaged is not None:
                if wam:
                    decay = min(0.999, (1 + step) / (10 + step))
                    with torch.no_grad():
                        for average, current in zip(
                            averaged.parameters(), model.parameters()
                        ):
                            average.lerp_(current, 1 - decay)
                        for average, current in zip(
                            averaged.buffers(), model.buffers()
                        ):
                            average.copy_(current)
                else:
                    policy_ema.step(model)
                if step == 1 or step % 100 == 0 or step == steps:
                    print(
                        f"step={step} loss={total:.6f} global_batch={world*batch*accumulation}",
                        flush=True,
                    )
                if step % args.save_every == 0 or step == steps:
                    payload = dict(step=step, config=policy, ema=averaged.state_dict())
                    save(args.output / f"step_{step:06d}.pt", payload)
                    save(
                        args.output / "last.pt",
                        dict(
                            payload,
                            model=model.state_dict(),
                            optimizer=optimizer.state_dict(),
                        ),
                    )
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
