"""Read local Stereo4D windows, original 3D tracks and motion labels."""

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

FIELDS = ("clip_id", "start_frame", "frame_step", "num_frames", "manual_group")


def read_manifest(path):
    """Read a local CSV with one 24-frame window per source video."""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing a required column in {path}. Expected {FIELDS}")
        rows = [{key: row[key] for key in FIELDS} for row in reader]
    if not rows:
        raise ValueError(f"Empty manifest: {path}")

    sources = set()
    for row in rows:
        uid = row["clip_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]{11}_[0-9]+", uid):
            raise ValueError(f"Invalid Stereo4D clip ID: {uid!r}")
        source = uid.rsplit("_", 1)[0]
        if source in sources:
            raise ValueError(f"{uid}: repeated source video")
        sources.add(source)
        for field in ("start_frame", "frame_step", "num_frames"):
            row[field] = int(row[field])
        if row["start_frame"] < 0 or row["frame_step"] != 1 or row["num_frames"] != 24:
            raise ValueError(f"{uid}: expected 24 consecutive frames")
    return rows


def frame_ids(row):
    return row["start_frame"] + row["frame_step"] * np.arange(
        row["num_frames"], dtype=np.int64
    )


@dataclass
class Window:
    paths: list
    size: tuple  # (width, height) before model resizing
    gt: np.ndarray  # [time, query, xyz] in the first camera's coordinate system
    uv: np.ndarray  # [query, xy] at time zero
    motion: np.ndarray  # [query], labels persist for the entire trajectory


def _world_points(path, ids):
    """Expand the ragged track-major observations for just this window."""
    with np.load(path, allow_pickle=False) as data:
        lengths = data["track_lengths"].astype(np.int64)
        times = data["track_indices"].astype(np.int64)
        coords = data["track_coordinates"].astype(np.float64)
        total = len(data["timestamps"])
        if ids[-1] >= total:
            raise ValueError(f"{path}: requested frame outside sequence")
        origin = data["camera2world"][ids[0]].astype(np.float64)

    if (
        lengths.ndim != 1
        or times.ndim != 1
        or np.any(lengths < 0)
        or lengths.sum() != times.size
        or coords.shape != (times.size, 3)
    ):
        raise ValueError(f"{path}: inconsistent track storage")
    if np.any(times < 0) or np.any(times >= total):
        raise ValueError(f"{path}: invalid observation time")

    track_ids = np.repeat(np.arange(len(lengths)), lengths)
    lookup = np.full(total, -1, dtype=np.int64)
    lookup[ids] = np.arange(len(ids))
    t = lookup[times]
    selected = t >= 0
    world = np.full((len(ids), len(lengths), 3), np.nan)
    world[t[selected], track_ids[selected]] = coords[selected]
    # One transform for the entire clip preserves world motion.
    return np.einsum("ij,tnj->tni", origin[:3, :3].T, world - origin[:3, 3])


def load_window(data_root, annotation_root, row, frames_root=None):
    uid = row["clip_id"]
    ids = frame_ids(row)
    folder = Path(annotation_root) / uid
    meta_path = folder / "meta.json"
    meta = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("clip_id", uid) != uid or meta["frame_ids"] != ids.tolist():
            raise ValueError(f"{uid}: meta.json and manifest disagree")
    with np.load(folder / "motion_tracks.npz", allow_pickle=False) as labels:
        if not np.array_equal(labels["frame_ids"], ids):
            raise ValueError(f"{uid}: motion labels and manifest disagree")
        motion_ids = labels["motion_track_ids"]

    images = Path(frames_root or annotation_root) / uid / "frames"
    paths = [images / f"{i:05d}.jpg" for i in range(len(ids))]
    with Image.open(paths[0]) as image:
        width, height = image.size
    if (width, height) != (meta.get("width", width), meta.get("height", height)):
        raise ValueError(f"{uid}: image dimensions disagree with meta.json")
    for path in paths[1:]:
        with Image.open(path) as image:
            if image.size != (width, height):
                raise ValueError(f"{path}: image size changed within clip")

    gt = _world_points(Path(data_root) / uid / f"{uid}.npz", ids)
    if (
        motion_ids.ndim != 1
        or motion_ids.dtype.kind not in "iu"
        or np.any(motion_ids < 0)
        or np.any(motion_ids >= gt.shape[1])
    ):
        raise ValueError(f"{uid}: invalid original motion track IDs")
    motion = np.zeros(gt.shape[1], dtype=bool)
    motion[motion_ids] = True

    # Rectified Stereo4D left camera with a 60-degree horizontal field of view.
    focal = 0.5 * width / np.tan(np.deg2rad(30.0))
    first = gt[0]
    in_front = np.isfinite(first).all(axis=-1) & (first[:, 2] > 1e-6)
    depth = np.where(in_front, first[:, 2], 1.0)
    u = focal * first[:, 0] / depth + width / 2
    v = focal * first[:, 1] / depth + height / 2
    later = np.isfinite(gt[1:]).all(axis=-1).any(axis=0)
    keep = in_front & (u >= 0) & (u < width) & (v >= 0) & (v < height) & later
    if not motion[keep].any():
        raise ValueError(f"{uid}: no eligible dynamic tracks")
    uv = np.stack([u[keep], v[keep]], axis=-1)
    return Window(paths, (width, height), gt[:, keep], uv, motion[keep])
