# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Adapted from DINOv2 and VGGT for SIFT-4D. See LICENSE.
"""Shared attention and two-dimensional rotary position embeddings."""

from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn


def patch_grid(rows, cols, device):
    return torch.cartesian_prod(
        torch.arange(rows, device=device), torch.arange(cols, device=device)
    )


@lru_cache(maxsize=16)
def rotary_table(length, head_dim, device, dtype):
    """Construct one shared lookup table for both spatial axes."""
    dim = head_dim // 2
    exponents = torch.arange(0, dim, 2, device=device).float() / dim
    inv_freq = 1.0 / (100.0**exponents)
    coords = torch.arange(length, device=device, dtype=inv_freq.dtype)
    angles = torch.einsum("i,j->ij", coords, inv_freq).to(dtype)
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos(), angles.sin()


def rotate(x, positions, table):
    cos, sin = table
    parts = []
    for axis, features in enumerate(x.chunk(2, dim=-1)):
        indices = positions[..., axis]
        first, second = features.chunk(2, dim=-1)
        perpendicular = torch.cat((-second, first), dim=-1)
        parts.append(
            features * F.embedding(indices, cos)[:, None]
            + perpendicular * F.embedding(indices, sin)[:, None]
        )
    return torch.cat(parts, dim=-1)


class Attention(nn.Module):
    def __init__(self, dim, heads, normalize=True):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.q_norm = nn.LayerNorm(dim // heads) if normalize else nn.Identity()
        self.k_norm = nn.LayerNorm(dim // heads) if normalize else nn.Identity()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, positions=None, position_count=None):
        batch, length, dim = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.heads, dim // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        q, k = self.q_norm(q), self.k_norm(k)
        if positions is not None:
            # Under autocast, the residual stream and the normalized queries
            # can have different dtypes. RoPE follows the normalized queries.
            table = rotary_table(position_count, q.size(-1), q.device, q.dtype)
            q = rotate(q, positions, table)
            k = rotate(k, positions, table)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(batch, length, dim))


class LayerScale(nn.Module):
    def __init__(self, dim, initial=1.0):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), initial))

    def forward(self, x):
        return x * self.gamma
