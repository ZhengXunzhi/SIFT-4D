# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


# Inspired by https://github.com/DepthAnything/Depth-Anything-V2
#
# Modified for SIFT-4D inference. Shared Depth Anything 3 and VGGT DPT blocks.
"""Four-scale token projection, positional encoding and top-down fusion."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _resize(x: Tensor, size: tuple[int, int]) -> Tensor:
    """Split large batches to stay below the interpolation kernel's element limit."""
    elements = size[0] * size[1] * x.shape[0] * x.shape[1]
    limit = 1_610_612_736
    if elements > limit:
        chunks = x.chunk(elements // limit + 1, dim=0)
        return torch.cat(
            [
                F.interpolate(c, size=size, mode="bilinear", align_corners=True)
                for c in chunks
            ]
        ).contiguous()
    return F.interpolate(x, size=size, mode="bilinear", align_corners=True)


def _add_position(x: Tensor, aspect: float, motion: bool) -> Tensor:
    """Add sinusoidal UV coordinates normalized by the image diagonal."""
    # UV grid inspired by https://github.com/microsoft/moge
    _, channels, height, width = x.shape
    diagonal = (aspect**2 + 1.0) ** 0.5
    end_x = (aspect / diagonal) * (width - 1) / width
    end_y = (1.0 / diagonal) * (height - 1) / height
    u, v = torch.meshgrid(
        torch.linspace(-end_x, end_x, width, dtype=x.dtype, device=x.device),
        torch.linspace(-end_y, end_y, height, dtype=x.dtype, device=x.device),
        indexing="xy",
    )

    # The two source heads use different frequency precision.
    double = motion and x.device.type != "mps"
    dtype = torch.float64 if double else torch.float32
    omega = torch.arange(channels // 4, device=x.device, dtype=dtype)
    omega = 1.0 / 100 ** (omega / (channels / 4.0))

    def embed(axis: Tensor) -> Tensor:
        angle = torch.einsum("m,d->md", axis.reshape(-1), omega)
        features = torch.cat((angle.sin(), angle.cos()), dim=1)
        return features.to(torch.float32 if motion else x.dtype)

    position = torch.cat((embed(u), embed(v)), dim=-1).view(height, width, channels)
    return (x + (position * 0.1).permute(2, 0, 1)[None]).to(x.dtype)


class _ResidualConvUnit(nn.Module):
    def __init__(self, features: int, inplace: bool):
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, 3, padding=1)
        self.conv2 = nn.Conv2d(features, features, 3, padding=1)
        # The motion checkpoint uses in-place ReLU, including on the skip path.
        self.activation = nn.ReLU(inplace=inplace)

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv1(self.activation(x))
        return self.conv2(self.activation(out)) + x


class _FusionBlock(nn.Module):
    def __init__(self, features: int, lateral: bool, motion: bool):
        super().__init__()
        # Preserve registration and initialization order for the two source heads.
        if motion:
            self.out_conv = nn.Conv2d(features, features, 1)
        if lateral:
            self.resConfUnit1 = _ResidualConvUnit(features, inplace=motion)
        self.resConfUnit2 = _ResidualConvUnit(features, inplace=motion)
        if not motion:
            self.out_conv = nn.Conv2d(features, features, 1)

    def forward(
        self, x: Tensor, skip: Tensor | None = None, size: tuple[int, int] | None = None
    ) -> Tensor:
        if skip is not None:
            x = x + self.resConfUnit1(skip)
        x = self.resConfUnit2(x)
        if size is None:
            size = (2 * x.shape[-2], 2 * x.shape[-1])
        return self.out_conv(_resize(x, size))


class _Pyramid(nn.Module):
    """DPT pyramid with the parameter names used by the released checkpoints."""

    def __init__(
        self,
        dim_in: int,
        patch_size: int,
        output_dim: int,
        features: int,
        out_channels: Sequence[int],
        *,
        motion: bool,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.motion = motion
        self.norm = nn.LayerNorm(dim_in)
        self.projects = nn.ModuleList(nn.Conv2d(dim_in, c, 1) for c in out_channels)
        c1, c2, _, c4 = out_channels
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(c1, c1, 4, stride=4),
                nn.ConvTranspose2d(c2, c2, 2, stride=2),
                nn.Identity(),
                nn.Conv2d(c4, c4, 3, stride=2, padding=1),
            ]
        )
        self.scratch = nn.Module()
        for level, channels in enumerate(out_channels, 1):
            layer = nn.Conv2d(channels, features, 3, padding=1, bias=False)
            setattr(self.scratch, f"layer{level}_rn", layer)
        self._add_fusion(features)
        self.scratch.output_conv1 = nn.Conv2d(features, features // 2, 3, padding=1)
        self.scratch.output_conv2 = nn.Sequential(
            nn.Conv2d(features // 2, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, output_dim, 1),
        )

    def _add_fusion(self, features: int, suffix: str = "") -> None:
        for level in range(1, 5):
            block = _FusionBlock(features, lateral=level < 4, motion=self.motion)
            setattr(self.scratch, f"refinenet{level}{suffix}", block)

    def _project(
        self, levels: Sequence[Tensor], height: int, width: int
    ) -> list[Tensor]:
        """Convert four sets of patch tokens into feature maps of different strides."""
        rows, cols = height // self.patch_size, width // self.patch_size
        maps = []
        for i, (projection, resize) in enumerate(
            zip(self.projects, self.resize_layers)
        ):
            x = self.norm(levels[i])
            x = x.permute(0, 2, 1).reshape(x.shape[0], x.shape[2], rows, cols)
            x = _add_position(projection(x), width / height, self.motion)
            if self.motion and not isinstance(resize, nn.Identity):
                x = x.to(resize.weight.dtype)
            x = resize(x)
            adapter = getattr(self.scratch, f"layer{i + 1}_rn")
            if self.motion:
                x = x.to(adapter.weight.dtype)
            maps.append(adapter(x))
        return maps

    def _fuse(self, maps: Sequence[Tensor], suffix: str = "") -> Tensor:
        fine, medium, coarse, base = maps
        refine4 = getattr(self.scratch, f"refinenet4{suffix}")
        refine3 = getattr(self.scratch, f"refinenet3{suffix}")
        refine2 = getattr(self.scratch, f"refinenet2{suffix}")
        refine1 = getattr(self.scratch, f"refinenet1{suffix}")
        x = refine4(base, size=coarse.shape[2:])
        x = refine3(x, coarse, size=medium.shape[2:])
        x = refine2(x, medium, size=fine.shape[2:])
        return refine1(x, fine)

    def _upsample(self, x: Tensor, height: int, width: int) -> Tensor:
        h = (height // self.patch_size) * self.patch_size
        w = (width // self.patch_size) * self.patch_size
        return _add_position(_resize(x, (h, w)), width / height, self.motion)

    def _predict(self, maps: Sequence[Tensor], height: int, width: int) -> Tensor:
        x = self._fuse(maps)
        if self.motion:
            x = x.to(self.scratch.output_conv1.weight.dtype)
        x = self._upsample(self.scratch.output_conv1(x), height, width)
        if self.motion:
            x = x.to(self.scratch.output_conv2[0].weight.dtype)
        return self.scratch.output_conv2(x).permute(0, 2, 3, 1)
