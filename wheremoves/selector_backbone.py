"""Variable-resolution, variable-K extension of the DINOv3 point selector.

Backbone, coordinate heads and dense patch-to-pixel projection follow the prior
DINOv3 ViT-S regression model. A 256-slot token bank uses its first K slots.
K changes sequence length, not parameter shapes, allowing rank-specific inputs.
"""

from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class MixedDINOv3PointSelector(nn.Module):
    def __init__(
        self,
        checkpoint_path: str | Path | None,
        *,
        max_points: int = 256,
        dense_embedding_dim: int = 8,
        activation_checkpointing: bool = False,
    ):
        super().__init__()
        import timm

        if max_points < 1 or dense_embedding_dim < 1:
            raise ValueError("Positive point-bank and embedding dimensions required")
        self.max_points = max_points
        self.patch_size = 16
        self.dense_embedding_dim = dense_embedding_dim
        self.activation_checkpointing = activation_checkpointing
        self.encoder = timm.create_model(
            "vit_small_patch16_dinov3",
            pretrained=False,
            img_size=(128, 128),
            dynamic_img_size=True,
        )
        if checkpoint_path is not None:
            raw = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            self.encoder.load_state_dict(raw.get("model", raw), strict=True)
        self.pretrained_prefix_tokens = int(self.encoder.num_prefix_tokens)
        embed_dim = int(self.encoder.embed_dim)
        self.point_tokens = nn.Parameter(torch.empty(1, max_points, embed_dim))
        nn.init.trunc_normal_(self.point_tokens, std=0.02)
        self.height_head = nn.Linear(embed_dim, 1)
        self.width_head = nn.Linear(embed_dim, 1)
        self.patch_embedding_head = nn.Linear(embed_dim, 16 * 16 * dense_embedding_dim)
        self.point_embedding_head = nn.Linear(embed_dim, dense_embedding_dim)

    def forward(
        self, image: torch.Tensor, num_points: int, return_dense_embeddings: bool = True
    ) -> tuple[torch.Tensor, ...]:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("Expected RGB tensor [B,3,H,W]")
        if num_points.__class__ is not int or not 1 <= num_points <= self.max_points:
            raise ValueError("num_points exceeds the learned token bank")
        batch, _, height, width = image.shape
        if min(height, width) < self.patch_size or height % 16 or width % 16:
            raise ValueError(
                "Pad the image to multiples of 16; preserve native label geometry"
            )
        tokens, rope = self.encoder._pos_embed(self.encoder.patch_embed(image))
        prefix = self.pretrained_prefix_tokens
        points = self.point_tokens[:, :num_points].expand(batch, -1, -1)
        tokens = self.encoder.norm_pre(
            torch.cat((tokens[:, :prefix], points, tokens[:, prefix:]), dim=1)
        )
        for block in self.encoder.blocks:
            # Capture K/rope for checkpoint recomputation even after a later
            # forward changes the rank's token count.
            def run(value, block=block, positional=rope, prefixes=prefix + num_points):
                block.attn.num_prefix_tokens = prefixes
                return block(value, rope=positional)

            tokens = (
                checkpoint(run, tokens, use_reentrant=False)
                if self.activation_checkpointing and self.training
                else run(tokens)
            )
        tokens = self.encoder.norm(tokens)
        points = tokens[:, prefix : prefix + num_points]
        y, x = (
            self.height_head(points).squeeze(-1).sigmoid(),
            self.width_head(points).squeeze(-1).sigmoid(),
        )
        if not return_dense_embeddings:
            return y, x
        spatial = tokens[:, prefix + num_points :]
        dense = self.patch_embedding_head(spatial).reshape(
            batch, height // 16, width // 16, 16, 16, self.dense_embedding_dim
        )
        dense = dense.permute(0, 1, 3, 2, 4, 5).reshape(
            batch, height, width, self.dense_embedding_dim
        )
        return y, x, dense, self.point_embedding_head(points)

    @staticmethod
    def pixel_coordinates(
        y: torch.Tensor, x: torch.Tensor, height: int, width: int
    ) -> torch.Tensor:
        """Use actual unpadded image dimensions for normalized regression."""
        if min(height, width) < 1 or y.shape != x.shape:
            raise ValueError("Invalid image geometry or prediction shapes")
        return torch.stack(
            (
                (x * (width - 1)).round().long().clamp(0, width - 1),
                (y * (height - 1)).round().long().clamp(0, height - 1),
            ),
            dim=-1,
        )
