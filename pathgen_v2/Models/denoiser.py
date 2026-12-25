"""Spatial epsilon prediction: 16 CXR tokens attend to 21 condition tokens."""

import math
import torch
from torch import nn


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dimension=128, max_period=1000):
        super().__init__()
        self.dimension, self.max_period = dimension, max_period

    def forward(self, time):
        half = self.dimension // 2
        frequencies = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=time.device, dtype=torch.float32)
            / (half - 1)
        )
        angles = time[:, None] * frequencies[None]
        return torch.cat([angles.sin(), angles.cos()], dim=-1)


class DenoiserBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(
            width, heads, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoderLayer(
            width,
            heads,
            dim_feedforward=width * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    def forward(self, query, condition):
        update, _ = self.cross_attention(
            self.norm(query), condition, condition, need_weights=False
        )
        return self.transformer(query + update)


class Denoiser(nn.Module):
    def __init__(self, width=1024, layers=3, heads=8, dropout=0.1, timesteps=1000):
        super().__init__()
        self.input = nn.Linear(1024, width)
        self.spatial_position = nn.Parameter(torch.empty(1, 16, width))
        nn.init.normal_(self.spatial_position, std=0.02)
        self.time = nn.Sequential(
            SinusoidalPosEmb(128, timesteps),
            nn.Linear(128, width * 4),
            nn.Mish(),
            nn.Linear(width * 4, width),
        )
        self.blocks = nn.ModuleList(
            [DenoiserBlock(width, heads, dropout) for _ in range(layers)]
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1024))

    def forward(self, noisy, time, condition):
        if noisy.ndim != 3 or tuple(noisy.shape[1:]) != (16, 1024):
            raise ValueError("Expected noisy CXR tokens shaped (B, 16, 1024).")
        encoded = self.input(noisy) + self.spatial_position
        query = encoded + self.time(time).unsqueeze(1)
        for block in self.blocks:
            query = block(query, condition)
        return self.output(query + encoded)
