"""SIFT-4D forward pass for one video and a first-frame query grid."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from .camera import process_ray_pose_estimation
from .decoder import MotionDecoder
from .encoder import Encoder
from .heads import DualDPT, GSDPTHead


class SIFT4D(nn.Module):
    """Encode once, estimate geometry, then decode the motion for each target."""

    def __init__(self):
        super().__init__()
        self.aggregator = Encoder()
        self.head = DualDPT(dim_in=3072)
        self.motion_decoder = MotionDecoder()
        self.motion_head = GSDPTHead(dim_in=1536)

    def forward(self, images: torch.Tensor, *, estimate_camera: bool = True):
        height, width = images.shape[-2:]
        features, times, motion_features = self.aggregator(images)

        # Both dense heads run in FP32, including under CUDA autocast.
        with torch.autocast(images.device.type, enabled=False):
            levels = [(patch.float(), camera.float()) for patch, camera in features]
            geometry = self.head(levels, H=height, W=width)
            rays = geometry["ray"]
            depth = geometry["depth"]
            points = rays[..., 3:] + rays[..., :3] * depth.unsqueeze(-1)
            result = {"pointmaps": points[0], "depth": depth[0]}
            if estimate_camera:
                c2w, intrinsics = process_ray_pose_estimation(
                    rays, geometry["ray_conf"], height, width
                )
                result.update(camera_c2w=c2w[0], intrinsics=intrinsics[0])
        del features, levels, geometry, rays

        tracks = []
        source = images[:, :1].float()
        for time in times.unbind(dim=1):
            # Cross-frame attention uses the full clip. Only the last projection
            # is restricted to the first frame, where the queries are defined.
            decoded = self.motion_decoder(images, motion_features, time)
            with torch.autocast(images.device.type, enabled=False):
                first = [level[:, :1].contiguous().float() for level in decoded]
                offset, _ = self.motion_head(first, source, frames_chunk_size=1)
                tracks.append(points[0, 0] + offset[0, 0])
            del decoded, first
        # Keep the learned self-displacement at t=0, as in the paper.
        result["tracks"] = torch.stack(tracks)
        return result


def load_model(checkpoint: str | Path, device: str = "cuda") -> SIFT4D:
    """Load the standalone FP32 safetensors file without a second model allocation."""
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Install a CUDA build of PyTorch or use --device cpu."
        )
    with torch.device("meta"):
        model = SIFT4D()
    weights = load_file(str(checkpoint), device="cpu")
    model.load_state_dict(weights, strict=True, assign=True)
    return model.to(device=device, dtype=torch.float32).eval().requires_grad_(False)


@torch.inference_mode()
def predict(
    model: SIFT4D, images: torch.Tensor, *, estimate_camera: bool = True
) -> dict[str, torch.Tensor]:
    """Predict a single [1,T,3,H,W] clip. Returned tensors have no batch axis."""
    if (
        images.ndim != 5
        or images.shape[0] != 1
        or images.shape[1] == 0
        or images.shape[2] != 3
    ):
        raise ValueError("Expected one nonempty RGB clip of shape [1,T,3,H,W].")
    if any(n < 14 or n % 14 for n in images.shape[-2:]):
        raise ValueError("Input height and width must be positive multiples of 14.")
    device = next(model.parameters()).device
    use_bf16 = device.type == "cuda"
    if use_bf16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("SIFT-4D CUDA inference requires BF16 support.")
    images = images.to(device).to(torch.bfloat16 if use_bf16 else torch.float32)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        return model(images, estimate_camera=estimate_camera)
