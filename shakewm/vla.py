"""Decoder-free, chunk-scoped visual memory and time-aligned physical conditioning for a VLA."""

import math
from typing import NamedTuple

import torch
from torch import nn

from .mot import mlp, zero_linear


class ChunkForecast(NamedTuple):
    visual: torch.Tensor  # [B,H,2P,D] absolute V-JEPA features
    physics: torch.Tensor  # [B,H,25] standardized physical coordinates
    memory: torch.Tensor  # [B,Q,A] resampled visual memory
    physical_fields: torch.Tensor  # [B,H,3A] cached AdaLN parameters


class ResamplerLayer(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(width), mlp(width, 4 * width, width))

    def forward(self, queries, media):
        q = self.norm(queries)
        kv = torch.cat((media, q), dim=1)
        queries = queries + self.attention(q, kv, kv, need_weights=False)[0]
        return queries + self.ff(queries)


class DynamicVLAAdapter(nn.Module):
    """Call start_chunk once, then reuse the result across action denoising passes."""

    def __init__(self, visual_dim, action_dim, heads=4, tokens=16):
        super().__init__()
        if not 16 <= tokens <= 32 or action_dim % heads:
            raise ValueError("expected 16–32 visual queries and head-divisible action width")
        self.visual_in = nn.Linear(2 * visual_dim, action_dim)
        self.latents = nn.Parameter(torch.randn(tokens, action_dim) / math.sqrt(action_dim))
        self.layers = nn.ModuleList(ResamplerLayer(action_dim, heads) for _ in range(2))
        self.media_norm = nn.LayerNorm(action_dim)
        self.cross = nn.MultiheadAttention(action_dim, heads, batch_first=True)
        self.action_norm = nn.LayerNorm(action_dim)
        self.physical = nn.Sequential(nn.Linear(25, action_dim), nn.SiLU(), zero_linear(action_dim, 3 * action_dim))

    def start_chunk(self, model, z, p, horizon):
        """Supply the latest fully delivered, contiguous standardized history at the chunk origin."""
        if model.variant != "physical":
            raise ValueError("a learned full-physics checkpoint is required for VLA inference")
        future, physics = model.rollout(z, p, horizon)
        media = self.visual_in(torch.cat((future, future - z[:, -1:]), dim=-1))
        width = media.size(-1)
        angles = torch.arange(horizon, device=z.device)[:, None] * torch.exp(
            -math.log(10000) * torch.arange(0, width, 2, device=z.device) / width
        )
        timing = torch.stack((angles.sin(), angles.cos()), -1).flatten(1)[:, :width]
        media = self.media_norm((media + timing.to(media)[:, None]).flatten(1, 2))
        queries = self.latents.expand(len(z), -1, -1)
        for layer in self.layers:
            queries = layer(queries, media)
        return ChunkForecast(future, physics, queries, self.physical(physics))

    def forward(self, action, chunk, tubelet_indices):
        """Inject into action hidden states [B,L,A]. Indices [L] assign each action token a forecast interval."""
        if tubelet_indices.dtype != torch.long or tubelet_indices.shape != (action.size(1),):
            raise ValueError("supply one integer future tubelet index per action token")
        field = chunk.physical_fields.index_select(1, tubelet_indices)
        scale, shift, gate = field.chunk(3, dim=-1)
        normalized = self.action_norm(action)
        compensation = normalized * scale + shift
        query = normalized + compensation
        delta = self.cross(query, chunk.memory, chunk.memory, need_weights=False)[0]
        return action + (1 + gate) * delta + compensation
