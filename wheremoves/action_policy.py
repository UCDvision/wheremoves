"""RoboCasa action diffusion policy with per-block trajectory conditioning."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


from diffusers import DDPMScheduler
from oat.perception.fused_obs_encoder import FusedObservationEncoder
from oat.policy.diffpolicy import DiffusionTransformerPolicy


def make_policy(audit, *, vision_pretrained=True, embed_dim=256, n_layers=4, n_heads=4):
    shape = {"action": {"shape": [7]}, "obs": {}}
    for key, dims in audit["shapes"].items():
        shape["obs"][key] = {
            "shape": dims,
            "type": "rgb" if key in audit["cameras"] else "state",
        }
    encoder = FusedObservationEncoder(
        shape_meta=shape,
        vision_encoder=dict(
            _target_="oat.perception.robomimic_vision_encoder.RobomimicRgbEncoder",
            crop_shape=[116, 116],
            share_rgb_model=False,
            eval_fixed_crop=True,
            pretrained=vision_pretrained,
        ),
        state_encoder=dict(
            _target_="oat.perception.state_encoder.ProjectionStateEncoder", out_dim=None
        ),
    )
    policy = DiffusionTransformerPolicy(
        shape_meta=shape,
        obs_encoder=encoder,
        horizon=32,
        n_obs_steps=2,
        n_action_steps=16,
        embed_dim=embed_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        dropout=0.1,
        noise_scheduler=DDPMScheduler(
            num_train_timesteps=100,
            beta_schedule="squaredcos_cap_v2",
            prediction_type="epsilon",
            clip_sample=True,
        ),
        num_inference_steps=100,
    )
    # Causal attention lets the second observation condition actions from step 1 onward.
    assert torch.isneginf(policy.model.memory_mask[0, 2])
    assert policy.model.memory_mask[1, 2] == 0
    assert torch.isneginf(policy.model.mask[0, 1])
    return policy


class PerceiverBlock(nn.Module):
    def __init__(self, dim=256, heads=4, dropout=0.1):
        super().__init__()
        self.q1, self.q2, self.kv, self.ff = (
            nn.LayerNorm(dim),
            nn.LayerNorm(dim),
            nn.LayerNorm(dim),
            nn.LayerNorm(dim),
        )
        self.self_attn = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
        )

    def forward(self, q, x, key_padding_mask=None):
        z = self.q1(q)
        q = q + self.self_attn(z, z, z, need_weights=False)[0]
        q = (
            q
            + self.cross_attn(
                self.q2(q),
                self.kv(x),
                self.kv(x),
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )[0]
        )
        return q + self.mlp(self.ff(q))


class TrackPerceiver(nn.Module):
    def __init__(
        self,
        output_dim,
        blocks=2,
        allow_empty=False,
        latent_dim=256,
        n_heads=4,
        mlp_hidden_dim=256,
    ):
        super().__init__()
        self.allow_empty = allow_empty
        self.track_mlp = nn.Sequential(
            nn.Linear(32 * 3, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, mlp_hidden_dim // 2),
            nn.GELU(),
        )
        self.input_projection = nn.Linear(mlp_hidden_dim // 2, latent_dim)
        self.queries = nn.Parameter(torch.randn(1, 8, latent_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [PerceiverBlock(latent_dim, n_heads) for _ in range(blocks)]
        )
        self.output = nn.Linear(latent_dim, output_dim)

    def forward(self, tracks, valid=None):
        assert tracks.shape[-2:] == (32, 3)
        if valid is not None:
            assert valid.shape == tracks.shape[:2]
            has_tracks = valid.any(1)
            if not self.allow_empty:
                assert has_tracks.all()
            elif not has_tracks.all():
                # MultiheadAttention cannot receive a row with every key
                # masked. Temporarily expose a dummy key, then zero its output.
                valid = valid.clone()
                valid[~has_tracks, 0] = True
        x = self.input_projection(self.track_mlp(tracks.flatten(-2)))
        q = self.queries.expand(len(x), -1, -1)
        padding = None if valid is None else ~valid.bool()
        for block in self.blocks:
            q = block(q, x, padding)
        result = self.output(q)
        if valid is not None and self.allow_empty:
            result = result * has_tracks[:, None, None]
        return result


def subgoal_coordinates(current, future, eef_position, base_rotation, valid):
    """Current locations and future target offsets in the controller base frame.

    `base_rotation` maps column vectors from base to world. Future world
    positions stay fixed when current positions change: they are subgoals,
    not velocities translated along with the current robot surface.
    """
    current = np.asarray(current, dtype=np.float32)
    future = np.asarray(future, dtype=np.float32)
    rotation = np.asarray(base_rotation, dtype=np.float32)
    locations = ((current - eef_position) @ rotation) / 0.25
    targets = ((future - current[:, None]) @ rotation) / 0.05
    result = np.concatenate([locations[:, None], targets], axis=1).astype(np.float32)
    result[~np.asarray(valid, dtype=bool)] = 0
    return result


class SubgoalEncoder(TrackPerceiver):
    def __init__(self, output_dim=256, latent_dim=256, tokens=4, n_heads=4):
        super().__init__(
            output_dim,
            allow_empty=True,
            latent_dim=latent_dim,
            n_heads=n_heads,
            mlp_hidden_dim=latent_dim,
        )
        self.track_mlp[0] = nn.Linear(33 * 3, latent_dim)
        self.queries = nn.Parameter(torch.randn(1, tokens, latent_dim) * 0.02)

    def forward(self, tracks, valid):
        # Each policy track includes its start and all 32 future displacements.
        assert tracks.shape[-2:] == (33, 3)
        present = valid.bool().any(1)
        padding = ~valid.bool().clone()
        padding[~present, 0] = False
        x = self.input_projection(self.track_mlp(tracks.flatten(-2)))
        q = self.queries.expand(len(x), -1, -1)
        for block in self.blocks:
            q = block(q, x, padding)
        return self.output(q) * present[:, None, None]


class SubgoalAttention(nn.Module):
    def __init__(self, embed_dim=256, n_heads=4):
        super().__init__()
        self.query_norm = nn.LayerNorm(embed_dim)
        self.track_norm = nn.LayerNorm(embed_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim, n_heads, dropout=0.1, batch_first=True
        )
        nn.init.zeros_(self.attention.out_proj.weight)
        nn.init.zeros_(self.attention.out_proj.bias)

    def forward(self, hidden, tracks, present):
        memory = self.track_norm(tracks)
        update = self.attention(
            self.query_norm(hidden), memory, memory, need_weights=False
        )[0]
        return hidden + update * present[:, None, None]


class SubgoalDiffusionPolicy(nn.Module):
    def __init__(
        self,
        audit,
        initial_state=None,
        *,
        vision_pretrained=True,
        embed_dim=256,
        n_layers=4,
        n_heads=4,
        track_latent_dim=256,
        track_tokens=4,
        track_heads=4,
    ):
        super().__init__()
        initial = make_policy(
            audit,
            vision_pretrained=vision_pretrained,
            embed_dim=embed_dim,
            n_layers=n_layers,
            n_heads=n_heads,
        )
        if initial_state is not None:
            initial.load_state_dict(initial_state)
        self.obs_encoder = initial.obs_encoder
        self.model = initial.model
        self.normalizer = initial.normalizer
        self.noise_scheduler = initial.noise_scheduler
        self.track_encoder = SubgoalEncoder(
            embed_dim, track_latent_dim, track_tokens, track_heads
        )
        self.track_attention = nn.ModuleList(
            [SubgoalAttention(embed_dim, n_heads) for _ in self.model.decoder.layers]
        )
        self.runtime_subgoals = None

    def set_normalizer(self, normalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())
        self.obs_encoder.set_normalizer(normalizer)

    def conditions(self, batch):
        subgoals = batch.get("subgoals", self.runtime_subgoals)
        if subgoals is None:
            raise ValueError("subgoal coordinates were not provided")
        if isinstance(subgoals, np.ndarray):
            subgoals = torch.as_tensor(subgoals, device=batch["tracks"].device)[None]
        valid = batch["track_valid"].bool()
        return (
            self.obs_encoder(batch["obs"]),
            self.track_encoder(subgoals, valid),
            valid.any(1),
        )

    def denoise(self, sample, timestep, conditions):
        observations, tracks, present = conditions
        m = self.model
        timesteps = (
            torch.as_tensor(timestep, device=sample.device)
            .reshape(-1)
            .expand(len(sample))
        )
        time = m.time_emb(timesteps)[:, None]
        conditioning = torch.cat([time, m.cond_obs_emb(observations)], dim=1)
        memory = m.encoder(
            m.drop(conditioning + m.cond_pos_emb[:, : conditioning.shape[1]])
        )
        hidden = m.drop(m.input_emb(sample) + m.pos_emb[:, : sample.shape[1]])
        for block, guidance in zip(m.decoder.layers, self.track_attention):
            hidden = block(hidden, memory, tgt_mask=m.mask, memory_mask=m.memory_mask)
            hidden = guidance(hidden, tracks, present)
        if m.decoder.norm is not None:
            hidden = m.decoder.norm(hidden)
        return m.head(m.ln_f(hidden))

    def forward(self, batch):
        actions = self.normalizer["action"].normalize(batch["action"])
        noise = torch.randn_like(actions)
        steps = torch.randint(0, 100, (len(actions),), device=actions.device)
        noisy = self.noise_scheduler.add_noise(actions, noise, steps)
        return F.mse_loss(self.denoise(noisy, steps, self.conditions(batch)), noise)

    @torch.no_grad()
    def predict_action(self, batch):
        conditions = self.conditions(batch)
        actions = torch.randn((len(conditions[0]), 32, 7), device=conditions[0].device)
        self.noise_scheduler.set_timesteps(100)
        for step in self.noise_scheduler.timesteps:
            actions = self.noise_scheduler.step(
                self.denoise(actions, step, conditions), step, actions
            ).prev_sample
        actions = self.normalizer["action"].unnormalize(actions)
        return dict(action=actions[:, :16], action_pred=actions)

    def get_optimizer(self, *, observation_lr=1e-6, denoiser_lr=5e-6, track_lr=5e-5):
        # All observation, denoising and trajectory parameters are trained.
        # Only fixed normalization statistics are nontrainable.
        return torch.optim.AdamW(
            [
                dict(params=self.obs_encoder.parameters(), lr=observation_lr),
                dict(params=self.model.parameters(), lr=denoiser_lr),
                dict(
                    params=list(self.track_encoder.parameters())
                    + list(self.track_attention.parameters()),
                    lr=track_lr,
                ),
            ],
            betas=(0.9, 0.95),
            weight_decay=0,
        )


class PerViewSubgoalPolicy(SubgoalDiffusionPolicy):
    def __init__(self, audit, *, track_layers=4, track_tokens=16, **kwargs):
        super().__init__(audit, track_tokens=track_tokens, **kwargs)
        if track_layers < len(self.track_encoder.blocks):
            raise ValueError("Use at least the original two Perceiver blocks")
        dim = self.track_encoder.queries.shape[-1]
        heads = kwargs.get("track_heads", 8)
        self.track_encoder.blocks.extend(
            PerceiverBlock(dim, heads)
            for _ in range(track_layers - len(self.track_encoder.blocks))
        )
