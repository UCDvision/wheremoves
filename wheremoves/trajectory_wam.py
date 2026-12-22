"""The RoboCasa trajectory WAM checkpoint architecture."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F


def limit_head_rms(x, limit):
    scale = (
        (x.float().square().mean(-1, keepdim=True) / (limit * limit))
        .clamp_min(1)
        .rsqrt()
    )
    return (x.float() * scale).to(x.dtype)


def quaternion_matrix_xyzw(quaternion):
    x, y, z, w = F.normalize(quaternion.float(), dim=-1).unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        -1,
    ).reshape(*quaternion.shape[:-1], 3, 3)


def canonical_proprio_features(proprio, base_rotation):
    """Current-frame features and causal one-step motion, in target axes."""
    with torch.autocast(proprio.device.type, enabled=False):
        p = proprio.float()
        rotation = base_rotation.float()
        positions = (p[..., :3] - p[:, -1:, :3]) @ rotation
        orientations = rotation.transpose(-1, -2)[:, None] @ quaternion_matrix_xyzw(
            p[..., 3:7]
        )
        orientation6 = orientations[..., :2].transpose(-1, -2).flatten(-2)
        prop = torch.cat([positions / 0.25, orientation6, p[..., 7:] / 0.04], -1)
        translation = ((p[:, -1, :3] - p[:, -2, :3])[:, None] @ rotation)[:, 0] * (
            32 / 0.25
        )
        delta = orientations[:, -1] @ orientations[:, -2].transpose(-1, -2)
        angular = (
            torch.stack(
                [
                    delta[:, 2, 1] - delta[:, 1, 2],
                    delta[:, 0, 2] - delta[:, 2, 0],
                    delta[:, 1, 0] - delta[:, 0, 1],
                ],
                -1,
            )
            * 16
        )
        gripper = (p[:, -1, 7:] - p[:, -2, 7:]) * (32 / 0.04)
        motion = torch.cat([translation, angular, gripper], -1)
    return prop, motion


class Attention(nn.Module):
    def __init__(self, dim, heads, qk_rms_limit):
        super().__init__()
        self.heads = heads
        self.qk_rms_limit = qk_rms_limit
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x, memory=None, valid=None):
        memory = x if memory is None else memory
        batch, count, dim = x.shape
        q = (
            self.q(x)
            .reshape(batch, count, self.heads, dim // self.heads)
            .transpose(1, 2)
        )
        k, v = (
            self.kv(memory)
            .reshape(batch, -1, 2, self.heads, dim // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        q = limit_head_rms(q, self.qk_rms_limit)
        k = limit_head_rms(k, self.qk_rms_limit)
        mask = (
            None
            if valid is None or (q.is_cuda and bool(valid.all()))
            else valid[:, None, None, :]
        )
        output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(output.transpose(1, 2).reshape(batch, count, dim))


class Block(nn.Module):
    def __init__(self, dim, heads, qk_rms_limit):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(6)])
        self.self_attention = Attention(dim, heads, qk_rms_limit)
        self.image_attention = Attention(dim, heads, qk_rms_limit)
        self.text_attention = Attention(dim, heads, qk_rms_limit)
        self.scene_query_norm = nn.LayerNorm(dim)
        self.scene_memory_norm = nn.LayerNorm(dim)
        self.scene_attention = Attention(dim, heads, qk_rms_limit)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)
        )
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))

    def forward(self, x, images, text, text_valid, time, valid, scene, scene_valid):
        shift, scale = self.modulation(time).chunk(2, -1)
        z = self.norms[0](x) * (1 + scale[:, None]) + shift[:, None]
        x = x + self.self_attention(z, valid=valid)
        x = x + self.image_attention(self.norms[1](x), self.norms[2](images))
        update = self.scene_attention(
            self.scene_query_norm(x), self.scene_memory_norm(scene), scene_valid
        )
        x = x + update * scene_valid.any(-1)[:, None, None]
        x = x + self.text_attention(self.norms[3](x), self.norms[4](text), text_valid)
        return x + self.mlp(self.norms[5](x))


class TrajectoryWAM(nn.Module):
    """Predict 32 normalized displacements per query in one decoder pass."""

    def __init__(
        self,
        *,
        dim,
        depth,
        heads,
        image_model,
        qk_rms_limit,
        scene_context_points,
        scene_patch_size,
    ):
        import timm

        super().__init__()
        self.dim = dim
        self.checkpoint_blocks = False
        self.scene_context_points = scene_context_points
        self.scene_patch_size = scene_patch_size
        self.image_encoder = timm.create_model(
            image_model, pretrained=False, img_size=128, dynamic_img_size=True
        )
        self.image_projection = nn.Linear(self.image_encoder.embed_dim, dim)
        self.noise_projection = nn.Linear(32 * 3, dim)
        self.point_projection = nn.Sequential(
            nn.Linear(5, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.camera_embedding = nn.Embedding(3, dim)
        self.history_embedding = nn.Embedding(2, dim)
        self.image_position = nn.Linear(2, dim)
        self.proprio_projection = nn.Sequential(
            nn.Linear(11, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.motion_projection = nn.Sequential(
            nn.Linear(8, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.text_projection = nn.Linear(512, dim)
        self.time_projection = nn.Sequential(
            nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.blocks = nn.ModuleList(
            [Block(dim, heads, qk_rms_limit) for _ in range(depth)]
        )
        self.output = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 32 * 3))
        self.scene_projection = nn.Sequential(
            nn.Linear(7 * scene_patch_size**2, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.scene_type = nn.Parameter(torch.empty(1, 1, dim))
        nn.init.normal_(self.scene_type, std=0.02)
        self.register_buffer(
            "image_mean",
            torch.tensor([0.485, 0.456, 0.406])[None, None, None, :, None, None],
        )
        self.register_buffer(
            "image_std",
            torch.tensor([0.229, 0.224, 0.225])[None, None, None, :, None, None],
        )

    def encode_scene(self, batch):
        xyz = batch["scene_dense_xyz"].float()
        valid = batch["scene_dense_valid"].bool()
        if xyz.shape[1:] != (3, 128, 128, 3) or valid.shape != xyz.shape[:-1]:
            raise ValueError(
                "Expected three 128×128 XYZ maps and matching validity masks"
            )
        rgb = batch["images"][:, -1].float() / 127.5 - 1
        xyz = torch.where(valid[..., None], xyz, 0).permute(0, 1, 4, 2, 3)
        rgb = torch.where(valid[:, :, None], rgb, 0)
        pixels = torch.cat([xyz, rgb, valid[:, :, None].float()], 2)
        count = pixels.shape[0]
        patch = self.scene_patch_size
        packed = F.unfold(
            pixels.reshape(count * 3, 7, 128, 128), kernel_size=patch, stride=patch
        )
        scene = self.scene_projection(packed.transpose(1, 2)).reshape(
            count, -1, self.dim
        )
        mask = F.max_pool2d(
            valid.reshape(count * 3, 1, 128, 128).float(), patch, stride=patch
        )
        camera = self.camera_embedding.weight.repeat_interleave(
            self.scene_context_points, dim=0
        )[None]
        return scene + camera + self.scene_type, mask.reshape(count, -1).bool()

    def conditions(self, batch):
        rgb = (batch["images"].float() / 255 - self.image_mean) / self.image_std
        count = rgb.shape[0]
        tokens = self.image_encoder.forward_features(
            rgb.reshape(count * 6, 3, 128, 128)
        )
        tokens = tokens[:, self.image_encoder.num_prefix_tokens :]
        tokens = self.image_projection(tokens).reshape(count, 2, 3, 64, self.dim)
        coords = torch.linspace(-1, 1, 8, device=rgb.device)
        y, x = torch.meshgrid(coords, coords, indexing="ij")
        pos = self.image_position(torch.stack((x, y), -1).reshape(-1, 2))
        history = self.history_embedding.weight[None]
        tokens = (
            tokens
            + pos[None, None, None]
            + self.camera_embedding.weight[None, None, :, None]
        )
        tokens = tokens + history[:, :, None, None]
        prop, motion = canonical_proprio_features(
            batch["proprio"], batch["base_rotation"]
        )
        images = torch.cat(
            [tokens.flatten(1, 3), self.proprio_projection(prop) + history], 1
        )
        images = torch.cat([images, self.motion_projection(motion)[:, None]], 1)
        text = self.text_projection(batch["text"].float())
        return images, text, batch["text_valid"].bool(), *self.encode_scene(batch)

    def forward(self, batch, conditions=None):
        if conditions is None:
            conditions = self.conditions(batch)
        images, text, text_valid, scene, scene_valid = conditions
        query = torch.cat([batch["initial"], batch["uv"]], -1)
        zeros = torch.zeros((*query.shape[:2], 96), device=query.device)
        hidden = self.noise_projection(zeros) + self.point_projection(query)
        hidden = hidden + self.camera_embedding(batch["camera"].long())
        half = self.dim // 2
        angle = torch.zeros((len(hidden), half), device=hidden.device)
        time = self.time_projection(torch.cat([angle.sin(), angle.cos()], -1))
        valid = batch["valid"].bool()
        for block in self.blocks:
            inputs = hidden, images, text, text_valid, time, valid, scene, scene_valid
            if self.training and self.checkpoint_blocks and hidden.shape[1] >= 1537:
                hidden = checkpoint(block, *inputs, use_reentrant=False)
            else:
                hidden = block(*inputs)
        output = self.output(hidden).reshape(*query.shape[:2], 32, 3)
        return output * valid[:, :, None, None]
