#!/usr/bin/env python3
"""Recreate or check Stereo4D JPEGs from authorized, local rectified clips.

The input videos are already rectified and synchronized Stereo4D left-eye clips.
Original VR180 videos cannot be substituted here. No network access is needed.
"""

import argparse
import csv
import hashlib
import json
import re
import tempfile
from pathlib import Path

from PIL import Image


def windows(root):
    """Read local windows and check their metadata."""
    with (root / "chosen_test_set.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    if not rows or len({r["clip_id"].rsplit("_", 1)[0] for r in rows}) != len(rows):
        raise ValueError("Expected one window per source video")
    for row in rows:
        uid = row["clip_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]{11}_[0-9]+", uid):
            raise ValueError("Invalid Stereo4D clip ID")
        start, step, size = map(
            int, (row["start_frame"], row["frame_step"], row["num_frames"])
        )
        if start < 0 or step != 1 or size != 24:
            raise ValueError(f"{uid}: expected 24 consecutive frames")
        meta = json.loads(
            (root / "motion_annotation" / uid / "meta.json").read_text(encoding="utf-8")
        )
        if (
            meta["clip_id"] != uid
            or meta["frame_ids"] != list(range(start, start + size))
            or len(meta["frame_sha256"]) != size
        ):
            raise ValueError(f"{uid}: metadata disagrees with manifest")
        yield meta


def decode(video, ids, output):
    """Match preparation exactly: CPU Decord, one thread, batches of four, Pillow JPEG."""
    from decord import VideoReader, cpu

    if not video.is_file():
        raise FileNotFoundError(video)
    reader = VideoReader(str(video), ctx=cpu(0), num_threads=1)
    if ids[-1] >= len(reader):
        raise ValueError(f"{video.name}: window ends after last frame")
    output.mkdir(parents=True, exist_ok=False)
    for offset in range(0, len(ids), 4):
        batch = reader.get_batch(ids[offset : offset + 4]).asnumpy()
        for t, rgb in enumerate(batch, offset):
            Image.fromarray(rgb).save(
                output / f"{t:05d}.jpg", quality=95, subsampling=0
            )


def check(folder, meta):
    for index, expected in enumerate(meta["frame_sha256"]):
        path = folder / f"{index:05d}.jpg"
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(
                f"{meta['clip_id']}/{path.name}: JPEG SHA-256 mismatch. "
                "Check rectification, frame alignment, source encode, Decord and Pillow versions."
            )
        with Image.open(path) as image:
            image.load()
            if (
                image.format != "JPEG"
                or image.mode != "RGB"
                or image.size != (meta["width"], meta["height"])
            ):
                raise ValueError(f"{path}: unexpected format or dimensions")


def prepare(benchmark, frames_root, clips=None):
    if clips is None:
        for meta in windows(benchmark):
            check(frames_root / meta["clip_id"] / "frames", meta)
        return
    if frames_root.exists() or frames_root.is_symlink():
        raise FileExistsError(
            f"{frames_root} already exists. Use --verify-only or choose a new directory."
        )
    for src in (benchmark, clips):
        if src.resolve() in frames_root.resolve().parents:
            raise ValueError(
                "Keep the local JPEG directory outside the benchmark and source directories"
            )
    frames_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=frames_root.parent, prefix=".sift-frames-"
    ) as tmp:
        stage = Path(tmp) / "private"
        for i, meta in enumerate(windows(benchmark), 1):
            uid = meta["clip_id"]
            folder = stage / uid / "frames"
            decode(clips / uid / f"{uid}-left_rectified.mp4", meta["frame_ids"], folder)
            check(folder, meta)
            print(f"[{i}] verified {uid}", flush=True)
        stage.rename(frames_root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        type=Path,
        required=True,
        help="Numeric dataset directory containing chosen_test_set.csv",
    )
    parser.add_argument(
        "--frames-root",
        type=Path,
        required=True,
        help="Separate local directory for <clip_id>/frames/00000.jpg etc.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--clips",
        type=Path,
        help="Directory containing <clip_id>/<clip_id>-left_rectified.mp4",
    )
    mode.add_argument(
        "--verify-only",
        action="store_true",
        help="Check local JPEGs without decoding videos",
    )
    args = parser.parse_args()
    prepare(args.benchmark, args.frames_root, args.clips)
    print("Verified all reference JPEG hashes and dimensions. Keep these images local.")


if __name__ == "__main__":
    main()
