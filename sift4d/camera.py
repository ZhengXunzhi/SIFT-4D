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
# Modified for SIFT-4D inference. Adapted from Depth Anything 3 ray utilities.
"""Recover camera-to-world poses and pixel intrinsics from predicted rays."""

import torch
from torch import Tensor

_TRIALS = 100
_SAMPLE_SIZE = 8
_MAX_INLIERS = 8000
_REPROJECTION_THRESHOLD = 0.2


def _reference_rays(ray: Tensor) -> Tensor:
    """Unproject cell centers with unit focal length on a 2 by 2 image plane."""
    batch, frames, rows, cols, _ = ray.shape
    device = ray.device
    max_y, max_x = 1 - 1 / rows, 1 - 1 / cols
    y, x = torch.meshgrid(
        torch.linspace(1 - max_y, 1 + max_y, rows, dtype=ray.dtype, device=device),
        torch.linspace(1 - max_x, 1 + max_x, cols, dtype=ray.dtype, device=device),
        indexing="ij",
    )
    pixels = torch.stack((x, y, torch.ones_like(x)), dim=-1)
    intrinsics = torch.eye(3, dtype=ray.dtype, device=device)
    intrinsics[:2, 2] = 1
    intrinsics = intrinsics.expand(batch, frames, 3, 3)
    directions = torch.einsum("bfij,hwj->bfhwi", intrinsics.inverse(), pixels)
    return directions.reshape(batch * frames, rows * cols, 3)


def _fit_homography(source: Tensor, target: Tensor, weights: Tensor) -> Tensor:
    """Weighted direct linear transform for one or more sets of 2D point pairs."""
    if source.shape[-2] < 4:
        raise ValueError("Camera estimation needs at least four inliers.")
    w = weights.sqrt().unsqueeze(-1)
    x, y = source.split(1, dim=-1)
    u, v = target.split(1, dim=-1)
    zero = torch.zeros_like(x)
    row_u = torch.cat(
        (-x * w, -y * w, -w, zero, zero, zero, x * u * w, y * u * w, u * w), dim=-1
    )
    row_v = torch.cat(
        (zero, zero, zero, -x * w, -y * w, -w, x * v * w, y * v * w, v * w), dim=-1
    )
    system = torch.cat((row_u, row_v), dim=-2)
    _, _, vh = torch.linalg.svd(system)
    transform = vh[..., -1, :].reshape(*source.shape[:-2], 3, 3)
    return transform / transform[..., 2:3, 2:3]


def _ransac(
    source: Tensor,
    target: Tensor,
    weights: Tensor,
    pool_size: int,
    samples: Tensor,
) -> Tensor:
    """Score homographies on all rays, then refit each frame on its consensus set."""
    frames, count, _ = source.shape
    device = source.device
    frame_ids = torch.arange(frames, device=device)
    candidates = torch.argsort(weights, descending=True, dim=1)[:, :pool_size]
    indices = candidates[:, samples]
    rows = frame_ids[:, None, None]
    transforms = _fit_homography(
        source[rows, indices].flatten(0, 1),
        target[rows, indices].flatten(0, 1),
        weights[rows, indices].flatten(0, 1),
    )

    homogeneous = torch.cat((source, torch.ones_like(source[..., :1])), dim=-1)
    points = homogeneous[:, None].expand(frames, _TRIALS, count, 3)
    projected = torch.bmm(points.reshape(-1, count, 3), transforms.transpose(1, 2))
    xy = projected[..., :2] / projected[..., 2:3]
    error = (
        (xy.reshape(frames, _TRIALS, count, 2) - target[:, None])
        .square()
        .sum(-1)
        .sqrt()
    )
    inliers = error < _REPROJECTION_THRESHOLD
    scores = (inliers * weights[:, None]).sum(dim=2)
    best_masks = inliers[frame_ids, scores.argmax(dim=1)]

    refined = []
    for index, mask in enumerate(best_masks):
        selected_weights = weights[index, mask]
        order = torch.argsort(selected_weights, descending=True)
        if len(order) > _MAX_INLIERS:
            # Keep the original sampling order even for ties between valid rays.
            keep = max(int(len(order) * 0.95), _MAX_INLIERS)
            order = order[:keep][torch.randperm(keep, device=device)[:_MAX_INLIERS]]
        refined.append(
            _fit_homography(
                source[index, mask][order],
                target[index, mask][order],
                selected_weights[order],
            )
        )
    return torch.stack(refined)


def _decompose(transform: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Recover rotation, reciprocal focal lengths and offsets by QL decomposition."""
    # Reversing the columns turns a QL decomposition into a QR decomposition.
    # https://www.reddit.com/r/learnmath/comments/v1crd7/linear_algebra_qr_to_ql_decomposition/
    reverse = transform.new_tensor([[0, 0, 1], [0, 1, 0], [1, 0, 0]])
    orthogonal, upper = torch.linalg.qr(transform @ reverse)
    rotation = orthogonal @ reverse
    lower = reverse @ upper @ reverse
    signs = lower.diagonal().sign()
    rotation = rotation * signs[None, :]
    lower = lower * signs[:, None]
    lower = lower / lower[2, 2]
    return rotation, lower.diagonal()[:2], lower[2, :2]


@torch.no_grad()
def process_ray_pose_estimation(
    ray: Tensor, ray_conf: Tensor, height: int, width: int
) -> tuple[Tensor, Tensor]:
    """Estimate cameras for a batch of videos.

    Rays have shape (B, T, h, w, 6), with world-space direction followed
    by origin. The SIFT-4D estimator assigns equal weight to valid rays,
    so the predicted confidence map `ray_conf` is accepted but unused.
    Pass the full image height and width to obtain intrinsics in pixels.

    Returns float32 camera-to-world matrices (B, T, 4, 4) and intrinsics
    (B, T, 3, 3) on the ray device. RANSAC uses the PyTorch random generator.
    """
    if ray.ndim != 5 or ray.shape[-1] != 6:
        raise ValueError("Expected rays with shape (B, T, h, w, 6).")
    batch, frames, rows, cols, _ = ray.shape
    count = rows * cols
    if count < _SAMPLE_SIZE:
        raise ValueError(
            f"Camera estimation needs at least {_SAMPLE_SIZE} rays per frame."
        )

    with torch.autocast(device_type=ray.device.type, enabled=False):
        ray = ray.float()
        reference = _reference_rays(ray)
        flat = ray.reshape(batch * frames, count, 6)
        target = flat[..., :3].clone()
        valid = (target[..., 2].abs() > 1e-4) & (reference[..., 2].abs() > 1e-4)
        weights = valid.to(ray.dtype)
        for directions in (reference, target):
            for axis in (0, 1):
                directions[..., axis][valid] /= directions[..., 2][valid]

        # Share sample ranks across frames. Process two frames at a time to
        # bound the memory needed for the 100 full-resolution projections.
        pool_size = max(_SAMPLE_SIZE, int(count * 0.3))
        samples = torch.stack(
            [
                torch.randperm(pool_size, device=ray.device)[:_SAMPLE_SIZE]
                for _ in range(_TRIALS)
            ]
        )
        estimates = []
        for start in range(0, batch * frames, 2):
            chunk = slice(start, start + 2)
            transforms = _ransac(
                reference[chunk, :, :2],
                target[chunk, :, :2],
                weights[chunk],
                pool_size,
                samples,
            )
            negative = torch.linalg.det(transforms) < 0
            transforms[negative] = -transforms[negative]
            estimates.extend(_decompose(matrix) for matrix in transforms)

        rotations, inverse_focals, offsets = zip(*estimates)
        centers = (flat[..., 3:] * weights[..., None]).sum(dim=1) / weights.sum(
            -1, keepdim=True
        )
        poses = torch.eye(4, dtype=ray.dtype, device=ray.device).repeat(
            batch, frames, 1, 1
        )
        poses[..., :3, :3] = torch.stack(rotations).reshape(batch, frames, 3, 3)
        poses[..., :3, 3] = centers.reshape(batch, frames, 3)

        focal = 1.0 / torch.stack(inverse_focals).reshape(batch, frames, 2)
        principal = torch.stack(offsets).reshape(batch, frames, 2) + 1.0
        intrinsics = torch.eye(3, dtype=ray.dtype, device=ray.device).repeat(
            batch, frames, 1, 1
        )
        intrinsics[..., 0, 0] = focal[..., 0] / 2 * width
        intrinsics[..., 1, 1] = focal[..., 1] / 2 * height
        intrinsics[..., 0, 2] = principal[..., 0] * width * 0.5
        intrinsics[..., 1, 2] = principal[..., 1] * height * 0.5
        return poses, intrinsics
