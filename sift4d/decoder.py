# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Adapted for SIFT-4D inference. See LICENSE.
"""Condition all four feature levels on the time token of a target frame."""

import torch
import torch.nn.functional as F
from torch import nn

from .attention import Attention, LayerScale, patch_grid


class Modulation(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lin = nn.Linear(dim, 3 * dim)

    def forward(self, time):
        return self.lin(F.silu(time))[:, None, :].chunk(3, dim=-1)


class MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class ConditionalBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.modulation = Modulation(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim)
        self.ls2 = LayerScale(dim, initial=0.01)

    def forward(self, x, positions, time, position_count):
        shift, scale, gate = self.modulation(time)
        # Modulate each frame separately, even in the global attention blocks.
        by_frame = x.reshape(len(time), -1, x.shape[-1])
        features = (1 + scale) * self.norm1(by_frame) + shift
        attended = self.attn(features.reshape_as(x), positions, position_count)
        x = x + (gate * attended.reshape_as(by_frame)).reshape_as(x)
        return x + self.ls2(self.mlp(self.norm2(x)))


class MotionDecoder(nn.Module):
    def __init__(self, dim=1536, heads=16, depth=2):
        super().__init__()

        def blocks():
            # Preserve the two-level indexing used by the released weights.
            return nn.ModuleList(
                [nn.ModuleList(ConditionalBlock(dim, heads) for _ in range(depth))]
            )

        self.frame_blocks = blocks()
        self.global_blocks = blocks()

    def forward(self, images, features, target_time):
        rows, cols = images.shape[-2] // 14, images.shape[-1] // 14
        x = torch.cat(features, dim=0)
        batch, frames, patches, dim = x.shape
        time = target_time.repeat(len(features), 1).repeat_interleave(frames, dim=0)
        grid = patch_grid(rows, cols, x.device)
        local_pos = grid.repeat(batch * frames, 1, 1)
        global_pos = local_pos.view(batch, frames * patches, 2)
        position_count = max(rows, cols)
        for local, global_block in zip(self.frame_blocks[0], self.global_blocks[0]):
            x = local(
                x.view(batch * frames, patches, dim), local_pos, time, position_count
            )
            x = global_block(
                x.view(batch, frames * patches, dim), global_pos, time, position_count
            )
        return x.view(batch, frames, patches, dim).chunk(len(features), dim=0)
