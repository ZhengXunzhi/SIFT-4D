"""RGB preprocessing shared by the demo and Stereo4D evaluation."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps


def _resize(image: Image.Image, size: int) -> torch.Tensor:
    image = ImageOps.exif_transpose(image).convert("RGB")
    longest = max(image.size)
    shape = tuple(round(n * size / longest) for n in image.size)
    grid = tuple(n // 14 * 14 for n in shape)
    if min(grid) < 14:
        raise ValueError("Each resized side must fit at least one 14-pixel patch.")
    # Match the two resampling passes used in the benchmark, without cropping.
    method = Image.Resampling.LANCZOS if longest > size else Image.Resampling.BICUBIC
    image = image.resize(shape, method).resize(grid, Image.Resampling.LANCZOS)
    return (
        torch.from_numpy(np.array(image))
        .permute(2, 0, 1)
        .contiguous()
        .float()
        .div_(255)
    )


def load_images(paths, size: int = 504) -> torch.Tensor:
    """Read paths or PIL images in input order. Return [1,T,3,H,W] RGB in [0,1]."""
    frames = []
    for item in paths:
        if isinstance(item, Image.Image):
            frames.append(_resize(item, size))
        else:
            with Image.open(Path(item)) as image:
                frames.append(_resize(image, size))
    if not frames:
        raise ValueError("No input frames.")
    if any(frame.shape != frames[0].shape for frame in frames):
        raise ValueError("The resized frames must all have the same resolution.")
    return torch.stack(frames).unsqueeze(0)
