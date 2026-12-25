"""Run SIFT-4D on an image sequence or video and save dense predictions."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sift4d import load_images, load_model, predict


def read_clip(source: Path, frames: int, stride: int, size: int):
    """Select frames from a lexically sorted directory or a local video."""
    if source.is_dir():
        paths = sorted(
            p for p in source.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        indices = list(range(0, len(paths), stride))[:frames]
        inputs = (paths[i] for i in indices)
    elif source.is_file():
        from decord import VideoReader, cpu

        video = VideoReader(str(source), ctx=cpu(0), num_threads=1)
        indices = list(range(0, len(video), stride))[:frames]
        inputs = (Image.fromarray(video[i].asnumpy()) for i in indices)
    else:
        raise FileNotFoundError(source)
    return load_images(inputs, size=size), np.asarray(indices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Video file or directory of ordered RGB frames",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/clip.npz"))
    parser.add_argument(
        "--frames", type=int, default=24, help="Maximum number of input frames"
    )
    parser.add_argument("--stride", type=int, default=1, help="Input sampling interval")
    parser.add_argument(
        "--size", type=int, default=504, help="Target long edge before patch alignment"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-camera", action="store_true", help="Skip camera fitting")
    args = parser.parse_args()
    if min(args.frames, args.stride) < 1 or args.size < 14:
        parser.error("Use positive frame and stride values and a size of at least 14.")
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")

    images, indices = read_clip(args.input, args.frames, args.stride, args.size)
    print(
        f"Processing {len(indices)} frames at {images.shape[-1]} x {images.shape[-2]}"
    )
    model = load_model(args.checkpoint, args.device)
    torch.manual_seed(0)  # Camera fitting uses randomized samples.
    output = predict(model, images, estimate_camera=not args.no_camera)
    arrays = {name: tensor.cpu().numpy() for name, tensor in output.items()}
    rgb = images[0].permute(0, 2, 3, 1).mul(255).round().byte().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **arrays, rgb=rgb, frame_indices=indices)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
