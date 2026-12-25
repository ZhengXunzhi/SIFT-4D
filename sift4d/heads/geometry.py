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
#
# Modified for SIFT-4D inference. Adapted from the Depth Anything 3 DualDPT head.
"""Dense depth and ray prediction from the four backbone feature levels."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from .pyramid import _Pyramid


class _Permute(nn.Module):
    def __init__(self, *dims: int):
        super().__init__()
        self.dims = dims

    def forward(self, x: Tensor) -> Tensor:
        return x.permute(*self.dims)


class DualDPT(_Pyramid):
    """Use separate depth and ray fusion paths on a common feature pyramid."""

    def __init__(
        self,
        dim_in: int,
        *,
        patch_size: int = 14,
        output_dim: int = 2,
        features: int = 256,
        out_channels: Sequence[int] = (256, 512, 1024, 1024),
    ) -> None:
        if output_dim != 2:
            raise ValueError(
                "The depth branch needs one depth and one confidence channel."
            )
        super().__init__(
            dim_in, patch_size, output_dim, features, out_channels, motion=False
        )
        self._add_fusion(features, "_aux")

        # All four auxiliary projections are part of the checkpoint. Inference
        # only uses the finest prediction. Their LayerNorm weights are shared.
        half = features // 2
        self.scratch.output_conv1_aux = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(features, half, 3, padding=1),
                nn.Conv2d(half, features, 3, padding=1),
                nn.Conv2d(features, half, 3, padding=1),
                nn.Conv2d(half, features, 3, padding=1),
                nn.Conv2d(features, half, 3, padding=1),
            )
            for _ in range(4)
        )
        norm = nn.LayerNorm(32)
        self.scratch.output_conv2_aux = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(half, 32, 3, padding=1),
                _Permute(0, 2, 3, 1),
                norm,
                _Permute(0, 3, 1, 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 7, 1),
            )
            for _ in range(4)
        )

    def _forward_chunk(
        self, tokens: Sequence[Tensor], height: int, width: int
    ) -> dict[str, Tensor]:
        maps = self._project(tokens, height, width)
        depth = self._predict(maps, height, width)
        aux = self.scratch.output_conv1_aux[-1](self._fuse(maps, "_aux"))
        aux = self._upsample(aux, height, width)
        rays = self.scratch.output_conv2_aux[-1](aux).permute(0, 2, 3, 1)
        return {
            "depth": depth[..., 0].exp(),
            "depth_conf": depth[..., 1].exp() + 1,
            "ray": rays[..., :6],
            "ray_conf": rays[..., 6].exp() + 1,
        }

    def forward(
        self,
        feats: Sequence[tuple[Tensor, Tensor]],
        H: int,
        W: int,
        patch_start_idx: int = 0,
        chunk_size: int | None = 8,
    ) -> dict[str, Tensor]:
        """Decode (patch, camera) token pairs. Rays store direction then origin."""
        batch, frames, _, _ = feats[0][0].shape
        tokens = [level[0].flatten(0, 1)[:, patch_start_idx:] for level in feats]
        if chunk_size is None or chunk_size >= frames:
            output = self._forward_chunk(tokens, H, W)
        else:
            if chunk_size <= 0:
                raise ValueError("chunk_size must be positive.")
            chunks = [
                self._forward_chunk([x[i : i + chunk_size] for x in tokens], H, W)
                for i in range(0, batch * frames, chunk_size)
            ]
            output = {
                key: torch.cat([part[key] for part in chunks]) for key in chunks[0]
            }
        return {
            key: value.unflatten(0, (batch, frames)) for key, value in output.items()
        }
