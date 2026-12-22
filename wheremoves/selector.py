"""WhereMoves RGB and language-conditioned point selectors."""

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .selector_backbone import MixedDINOv3PointSelector


class FilteredDINOv3PointSelector(MixedDINOv3PointSelector):
    def __init__(self, checkpoint_path=None, **kwargs):
        super().__init__(checkpoint_path, **kwargs)
        self.filtered_token = nn.Parameter(
            torch.empty(1, 1, self.point_tokens.shape[-1])
        )
        nn.init.trunc_normal_(self.filtered_token, std=0.02)

    def forward(self, image, num_points, return_dense_embeddings=True):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("Expected RGB [B,3,H,W]")
        if num_points.__class__ is not int or not 1 <= num_points <= self.max_points:
            raise ValueError("Invalid physical K")
        batch, _, h, w = image.shape
        if min(h, w) < 16 or h % 16 or w % 16:
            raise ValueError("Pad to multiples of 16")
        tokens, rope = self.encoder._pos_embed(self.encoder.patch_embed(image))
        prefix = self.pretrained_prefix_tokens
        points = self.point_tokens[:, :num_points].expand(batch, -1, -1)
        filtered = self.filtered_token.expand(batch, -1, -1)
        tokens = self.encoder.norm_pre(
            torch.cat((tokens[:, :prefix], points, filtered, tokens[:, prefix:]), 1)
        )
        n = num_points + 1
        for block in self.encoder.blocks:

            def run(value, block=block, positional=rope, prefixes=prefix + n):
                block.attn.num_prefix_tokens = prefixes
                return block(value, rope=positional)

            tokens = (
                checkpoint(run, tokens, use_reentrant=False)
                if self.activation_checkpointing and self.training
                else run(tokens)
            )
        tokens = self.encoder.norm(tokens)
        point_features = tokens[:, prefix : prefix + n]
        # The filtered token has no predicted coordinate, regression target,
        # Hungarian assignment, or physical center. Shared attention still
        # allows ordinary indirect gradients between all token representations.
        physical = point_features[:, :num_points]
        y = self.height_head(physical).squeeze(-1).sigmoid()
        x = self.width_head(physical).squeeze(-1).sigmoid()
        if not return_dense_embeddings:
            return y, x
        spatial = tokens[:, prefix + n :]
        dense = self.patch_embedding_head(spatial).reshape(
            batch, h // 16, w // 16, 16, 16, self.dense_embedding_dim
        )
        dense = dense.permute(0, 1, 3, 2, 4, 5).reshape(
            batch, h, w, self.dense_embedding_dim
        )
        return y, x, dense, self.point_embedding_head(point_features)


class MixedLanguagePointSelector(FilteredDINOv3PointSelector):
    def __init__(self, checkpoint_path=None, *, text_hidden_size=512, **kwargs):
        super().__init__(checkpoint_path, **kwargs)
        self.text_projection = nn.Linear(text_hidden_size, self.point_tokens.shape[-1])
        nn.init.trunc_normal_(self.text_projection.weight, std=0.02)
        nn.init.zeros_(self.text_projection.bias)

    def forward(
        self,
        image,
        num_points,
        text_features=None,
        text_attention_mask=None,
        return_dense_embeddings=True,
    ):
        if text_features is None:
            return self._forward(image, num_points, None, None, return_dense_embeddings)
        if (
            text_features.ndim != 3
            or text_features.shape[0] != len(image)
            or text_features.shape[-1] != self.text_projection.in_features
            or text_attention_mask.shape != text_features.shape[:2]
            or text_attention_mask.dtype != torch.bool
        ):
            raise ValueError(
                "Expected per-image CLIP features and a boolean token mask"
            )
        present = text_attention_mask.any(1)
        if bool(present.all()):
            return self._forward(
                image,
                num_points,
                text_features,
                text_attention_mask,
                return_dense_embeddings,
            )
        if not bool(present.any()):
            return self._forward(image, num_points, None, None, return_dense_embeddings)
        # Missing language means zero text slots, not a padded language prefix.
        # Group within this DDP forward, then restore the original image order.
        groups = [present.nonzero().flatten(), (~present).nonzero().flatten()]
        outputs = [
            self._forward(
                image[ids],
                num_points,
                text_features[ids] if index == 0 else None,
                text_attention_mask[ids] if index == 0 else None,
                return_dense_embeddings,
            )
            for index, ids in enumerate(groups)
        ]
        order = torch.cat(groups).argsort()
        return tuple(
            torch.cat([out[i] for out in outputs], 0)[order]
            for i in range(len(outputs[0]))
        )

    def _forward(self, image, k, text, valid, return_dense):
        if text is None:
            outputs = super().forward(image, k, return_dense_embeddings=return_dense)
            # DDP ranks can have different datasets. Keep a zero-gradient edge
            # for the text projection when this rank has no language samples.
            zero = (
                self.text_projection.weight.sum() + self.text_projection.bias.sum()
            ) * 0
            return (outputs[0] + zero, *outputs[1:])
        if (
            image.ndim != 4
            or image.shape[1] != 3
            or k.__class__ is not int
            or not 1 <= k <= self.max_points
        ):
            raise ValueError("Invalid RGB or physical K")
        b, _, h, w = image.shape
        if h % 16 or w % 16:
            raise ValueError("Images must be padded to multiples of 16")
        tokens, rope = self.encoder._pos_embed(self.encoder.patch_embed(image))
        prefix = self.pretrained_prefix_tokens
        points = self.point_tokens[:, :k].expand(b, -1, -1)
        filtered = self.filtered_token.expand(b, -1, -1)
        projected = self.text_projection(
            text.detach()
            .masked_fill(~valid[..., None], 0)
            .to(self.text_projection.weight.dtype)
        ).to(tokens.dtype)
        tokens = self.encoder.norm_pre(
            torch.cat(
                (tokens[:, :prefix], points, filtered, projected, tokens[:, prefix:]), 1
            )
        )
        spatial_start = prefix + k + 1 + projected.shape[1]
        keys = torch.cat(
            (
                torch.ones(b, prefix + k + 1, dtype=torch.bool, device=image.device),
                valid,
                torch.ones(
                    b, (h // 16) * (w // 16), dtype=torch.bool, device=image.device
                ),
            ),
            1,
        )
        mask = torch.zeros(
            b, 1, 1, tokens.shape[1], dtype=tokens.dtype, device=image.device
        ).masked_fill(~keys[:, None, None], float("-inf"))
        for block in self.encoder.blocks:

            def run(
                value,
                block=block,
                positional=rope,
                prefixes=spatial_start,
                attention_mask=mask,
            ):
                block.attn.num_prefix_tokens = prefixes
                return block(value, rope=positional, attn_mask=attention_mask)

            tokens = (
                checkpoint(run, tokens, use_reentrant=False)
                if self.activation_checkpointing and self.training
                else run(tokens)
            )
        tokens = self.encoder.norm(tokens)
        point_features = tokens[:, prefix : prefix + k + 1]
        physical = point_features[:, :k]
        y = self.height_head(physical).squeeze(-1).sigmoid()
        x = self.width_head(physical).squeeze(-1).sigmoid()
        if not return_dense:
            return y, x
        dense = self.patch_embedding_head(tokens[:, spatial_start:]).reshape(
            b, h // 16, w // 16, 16, 16, self.dense_embedding_dim
        )
        dense = dense.permute(0, 1, 3, 2, 4, 5).reshape(
            b, h, w, self.dense_embedding_dim
        )
        return y, x, dense, self.point_embedding_head(point_features)


def model_image(rgb, dataset, device):
    h, w = rgb.shape[:2]
    image = torch.from_numpy(rgb.copy()).to(device).permute(2, 0, 1).float() / 255
    mean = image.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = image.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    top = 4 if dataset == "syn4d" else 0
    return F.pad((image - mean) / std, (0, (-w) % 16, top, (-h) % 16 - top))[None], top


def load_selector(weights, device="cpu", *, language=False):
    """Load the released model using the full token bank and a strict tensor match."""
    from safetensors.torch import load_file

    cls = MixedLanguagePointSelector if language else FilteredDINOv3PointSelector
    model = cls()
    model.load_state_dict(load_file(str(weights)), strict=True)
    return model.to(device).eval()
