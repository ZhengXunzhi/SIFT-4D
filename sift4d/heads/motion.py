# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


# Inspired by https://github.com/DepthAnything/Depth-Anything-V2
#
# Modified for SIFT-4D inference. Adapted from the VGGT DPT prediction head.
"""Predict a 3D displacement and confidence at each source pixel."""

from collections.abc import Sequence

import torch
from torch import Tensor

from .pyramid import _Pyramid


class GSDPTHead(_Pyramid):
    """Four-level motion head for time-conditioned decoder tokens."""

    def __init__(
        self,
        dim_in: int,
        patch_size: int = 14,
        output_dim: int = 4,
        activation: str = "linear",
        conf_activation: str = "expp1",
        features: int = 256,
        out_channels: Sequence[int] = (256, 512, 1024, 1024),
        shortcut_dim: int = -1,
    ) -> None:
        if (output_dim, activation, conf_activation, shortcut_dim) != (
            4,
            "linear",
            "expp1",
            -1,
        ):
            raise ValueError(
                "SIFT-4D uses three linear displacements and one confidence channel."
            )
        super().__init__(
            dim_in, patch_size, output_dim, features, out_channels, motion=True
        )

    def _forward_chunk(
        self, tokens: Sequence[Tensor], height: int, width: int
    ) -> tuple[Tensor, Tensor]:
        batch, frames = tokens[0].shape[:2]
        maps = self._project([x.flatten(0, 1) for x in tokens], height, width)
        logits = self._predict(maps, height, width).unflatten(0, (batch, frames))
        return logits[..., :3], 1 + logits[..., 3].exp()

    def forward(
        self,
        aggregated_tokens_list: Sequence[Tensor],
        shortcut_info: Tensor,
        patch_start_idx: int = 0,
        frames_chunk_size: int | None = 8,
    ) -> tuple[Tensor, Tensor]:
        """Decode four feature tensors. The source images supply the output resolution."""
        _, frames, _, height, width = shortcut_info.shape
        tokens = [level[:, :, patch_start_idx:] for level in aggregated_tokens_list]
        if frames_chunk_size is None or frames_chunk_size >= frames:
            return self._forward_chunk(tokens, height, width)
        if frames_chunk_size <= 0:
            raise ValueError("frames_chunk_size must be positive.")
        predictions, confidences = [], []
        for start in range(0, frames, frames_chunk_size):
            chunk = [level[:, start : start + frames_chunk_size] for level in tokens]
            pred, conf = self._forward_chunk(chunk, height, width)
            predictions.append(pred)
            confidences.append(conf)
        return torch.cat(predictions, dim=1), torch.cat(confidences, dim=1)
