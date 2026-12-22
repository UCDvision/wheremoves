"""Prepare a recorded RoboCasa observation for a single WhereMoves replan."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from robocasa_trajectories.extract import extract, parse_video_id, window_slice

from .control import CAMERAS, PROPRIO


def encode_instruction(instruction, weights="ViT-B/32", device="cpu"):
    """Return the frozen CLIP final-layer token sequence and EOS-inclusive mask."""
    import clip

    model, _ = clip.load(str(weights), device=device, jit=False)
    model.float().eval().requires_grad_(False)
    with torch.inference_mode():
        ids = clip.tokenize([instruction], truncate=False).to(device)
        tokens = model.token_embedding(ids) + model.positional_embedding
        tokens = model.transformer(tokens.permute(1, 0, 2)).permute(1, 0, 2)
        tokens = model.ln_final(tokens)[0].cpu().numpy().astype(np.float16)
        valid = torch.arange(ids.shape[1], device=device) <= ids[0].argmax()
    return tokens, valid.cpu().numpy()


def recorded_observation(
    archive, video_id, frame, robocasa_assets, robosuite_assets, *, weights, device
):
    _, _, demo, camera = parse_video_id(video_id)
    if camera is not None:
        raise ValueError(
            "Use an episode ID without a camera suffix for a three-view replan"
        )
    with h5py.File(archive, "r") as handle:
        record = handle[f"data/demo_{demo}"]
        window_slice(frame, 1, len(record["states"]))
        history = (max(0, frame - 1), frame)
        obs = record["obs"]
        # Recorded v0.2 image archives already use the upright video orientation.
        images = np.asarray(
            [
                [obs[camera + "_image"][index] for camera in CAMERAS]
                for index in history
            ],
            dtype=np.uint8,
        )
        proprio = np.asarray(
            [np.concatenate([obs[key][index] for key in PROPRIO]) for index in history],
            dtype=np.float32,
        )
        quaternion = obs["robot0_base_quat"][frame]
        base_rotation = Rotation.from_quat(quaternion).as_matrix().astype(np.float32)
        instruction = json.loads(record.attrs["ep_meta"])["lang"].strip()

    tokens, text_valid = encode_instruction(instruction, weights, device)
    xyz = np.zeros((3, 128, 128, 3), dtype=np.float32)
    valid = np.zeros(xyz.shape[:-1], dtype=bool)
    for index, camera in enumerate(CAMERAS):
        window = extract(
            video_id,
            frame,
            1,
            archive=archive,
            camera=camera,
            robocasa_assets=robocasa_assets,
            robosuite_assets=robosuite_assets,
        )
        u, v = window["xy"].T
        xyz[index, v, u] = window["tracks"][:, 0]
        valid[index, v, u] = True
    return dict(
        images=images,
        proprio=proprio,
        xyz=xyz,
        valid=valid,
        base_rotation=base_rotation,
        text=tokens,
        text_valid=text_valid,
        selector_text=tokens,
        selector_text_valid=text_valid,
        instruction=np.asarray(instruction),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--frame-index", required=True, type=int)
    parser.add_argument("--robocasa-assets", required=True, type=Path)
    parser.add_argument("--robosuite-assets", required=True, type=Path)
    parser.add_argument(
        "--clip-weights", default="ViT-B/32", help="Optional local OpenAI CLIP weights"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    arrays = recorded_observation(
        args.archive,
        args.video_id,
        args.frame_index,
        args.robocasa_assets,
        args.robosuite_assets,
        weights=args.clip_weights,
        device=args.device,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
