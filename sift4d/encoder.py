# Copyright (c) Meta Platforms, Inc. and affiliates.
# Adapted from DINOv2 and Depth Anything 3 for SIFT-4D. See LICENSE.
"""ViT-G/14 with frame-local and global attention."""

import torch
import torch.nn.functional as F
from torch import nn

from .attention import Attention, LayerScale, patch_grid

try:
    from xformers.ops import SwiGLU as _XFormersSwiGLU
except ImportError:
    _XFormersSwiGLU = None


class TorchSwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x):
        gate, value = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(gate) * value)


def make_swiglu(dim):
    """Match the original encoder's packed projections and backend selection."""
    hidden = (int(4 * dim * 2 / 3) + 7) // 8 * 8
    if _XFormersSwiGLU is not None:
        return _XFormersSwiGLU(
            in_features=dim, hidden_features=hidden, out_features=dim, bias=True
        )
    return TorchSwiGLU(dim, hidden)


class Block(nn.Module):
    def __init__(self, dim, heads, normalize):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads, normalize)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = make_swiglu(dim)
        self.ls2 = LayerScale(dim)

    def forward(self, x, positions=None, position_count=None):
        x = x + self.ls1(self.attn(self.norm1(x), positions, position_count))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=14, stride=14)

    def forward(self, images):
        return self.proj(images).flatten(2).transpose(1, 2)


class VideoTransformer(nn.Module):
    """Insert camera and time tokens at block 13. Read four pairs of feature maps."""

    def __init__(self, dim=1536, heads=24, layers=(19, 27, 33, 39), start=13):
        super().__init__()
        self.layers = layers
        self.start = start
        self.patch_embed = PatchEmbed(dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.camera_token = nn.Parameter(torch.randn(1, 2, dim))
        self.time_token = nn.Parameter(torch.randn(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 37 * 37 + 1, dim))
        self.blocks = nn.ModuleList(
            Block(dim, heads, i >= start) for i in range(layers[-1] + 1)
        )
        self.norm = nn.LayerNorm(dim)

    def _position_embedding(self, rows, cols, dtype):
        if (rows, cols) == (37, 37):
            return self.pos_embed
        grid = self.pos_embed[:, 1:].float().reshape(1, 37, 37, -1)
        # Preserve the offset used by the pretrained DINOv2 interpolation.
        grid = F.interpolate(
            grid.permute(0, 3, 1, 2),
            mode="bicubic",
            scale_factor=((rows + 0.1) / 37, (cols + 0.1) / 37),
        )
        grid = grid.flatten(2).transpose(1, 2)
        return torch.cat((self.pos_embed[:, :1], grid), dim=1).to(dtype)

    def forward(self, images):
        batch, frames, _, height, width = images.shape
        rows, cols = height // 14, width // 14
        patches = self.patch_embed(images.flatten(0, 1))
        cls = self.cls_token.expand(batch * frames, -1, -1)
        x = torch.cat((cls, patches), dim=1)
        x = x + self._position_embedding(rows, cols, x.dtype)
        for i in range(self.start):
            x = self.blocks[i](x)

        x = x.unflatten(0, (batch, frames))
        camera = torch.cat(
            (
                self.camera_token[:, :1],
                self.camera_token[:, 1:].expand(-1, frames - 1, -1),
            ),
            dim=1,
        )
        camera = camera.expand(batch, -1, -1).unsqueeze(2)
        time = self.time_token.expand(batch, frames, -1).unsqueeze(2)
        x = torch.cat((camera, time, x[:, :, 1:]), dim=2)

        # The two prefix tokens have position zero. In global attention all
        # spatial tokens use the same position, irrespective of the frame.
        grid = patch_grid(rows, cols, images.device)
        prefix = grid.new_zeros((2, 2))
        local_pos = (
            torch.cat((prefix, grid + 1)).expand(batch * frames, -1, -1).contiguous()
        )
        global_pos = (
            torch.cat((prefix, torch.ones_like(grid)))
            .repeat(frames, 1)
            .expand(batch, -1, -1)
        )
        local_count = max(rows, cols) + 1
        features, motion = [], []
        for i in range(self.start, len(self.blocks)):
            block = self.blocks[i]
            if i % 2:
                x = block(x.flatten(1, 2), global_pos, 2).unflatten(1, (frames, -1))
            else:
                x = block(x.flatten(0, 1), local_pos, local_count).unflatten(
                    0, (batch, frames)
                )
                local = x
            if i in self.layers:
                pair = torch.cat((local, self.norm(x)), dim=-1)[:, :, 2:]
                cameras = torch.cat((local[:, :, 0], x[:, :, 0]), dim=-1)
                features.append((pair, cameras))
                motion.append(local[:, :, 2:])
        return features, x[:, :, 1], motion


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.pretrained = VideoTransformer()

    def forward(self, images):
        return self.pretrained(images)
