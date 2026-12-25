"""Read SIFT-4D predictions and prepare the shared scene for both viewers."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Rotate OpenCV (+x right, +y down, +z forward) to the gallery (+z up).
DISPLAY_ROTATION = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float32
)


def display_points(points):
    return np.asarray(points, dtype=np.float32) @ DISPLAY_ROTATION.T


@dataclass
class Scene:
    rgb: np.ndarray
    points: np.ndarray
    colors: np.ndarray
    tracks: np.ndarray
    line_colors: np.ndarray
    poses: np.ndarray
    intrinsics: np.ndarray
    center: np.ndarray
    radius: float
    query_ids: np.ndarray

    @property
    def centers(self):
        return display_points(self.poses[:, :3, 3])

    def frustum(self, index, depth):
        """Use the full predicted intrinsics, including the principal point."""
        return camera_frustum_segments(
            self.poses[index], self.intrinsics[index], self.rgb.shape[1:3], depth
        )


def camera_frustum_segments(c2w, intrinsics, source_hw, depth):
    """Calibrated wireframe with a top marker, in the same displayed world as tracks.

    The depth parameter scales the glyph while keeping the predicted center fixed.
    """
    if not np.isfinite(depth) or depth <= 0:
        raise ValueError("Camera glyph depth must be positive")
    h, w = map(int, source_hw)
    pixels = np.array(
        [
            [-0.5, -0.5],
            [w - 0.5, -0.5],
            [w - 0.5, h - 0.5],
            [-0.5, h - 0.5],
            [0.35 * w - 0.5, -0.5],
            [0.5 * w - 0.5, -0.16 * h - 0.5],
            [0.65 * w - 0.5, -0.5],
        ]
    )
    rays = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(intrinsics).T
    rays = rays / rays[:, 2:3] * depth
    camera_vertices = np.vstack((np.zeros((1, 3)), rays))
    world = camera_vertices @ c2w[:3, :3].T + c2w[:3, 3]
    vertices = display_points(world)
    edges = np.array(
        [
            [0, 1],
            [0, 2],
            [0, 3],
            [0, 4],
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 1],
            [5, 6],
            [6, 7],
            [7, 5],
        ]
    )
    return vertices[edges].astype(np.float32)


def moving_track_ids(xyz, ids, threshold):
    """Return finite tracks whose maximum pairwise 3D distance exceeds the cutoff."""
    keep = np.zeros(len(ids), dtype=bool)
    for start in range(0, len(ids), 2048):
        block_ids = ids[start : start + 2048]
        block = xyz[:, block_ids]
        finite = np.isfinite(block).all(axis=(0, 2))
        if not finite.all():
            block = block[:, finite]

        # The largest coordinate span and the box diagonal bound the true
        # diameter. Only tracks between these bounds need explicit frame pairs.
        span = np.ptp(block, axis=0)
        moving = span.max(axis=1) > threshold
        pending = np.flatnonzero(~moving & (np.linalg.norm(span, axis=1) > threshold))
        for t in range(len(block) - 1):
            if not pending.size:
                break
            delta = block[t + 1 :, pending] - block[t, pending]
            hit = (np.linalg.norm(delta, axis=2) > threshold).any(axis=0)
            moving[pending[hit]] = True
            pending = pending[~hit]
        keep[start + np.flatnonzero(finite)] = moving
    return ids[keep]


def sample_tracks(xyz, eligible, max_tracks, seed):
    """Draw without replacement, then color by the rank of the first 3D y coordinate."""
    if not len(eligible):
        return eligible, np.empty((0, 3), dtype=np.uint8)
    from matplotlib import colormaps

    rng = np.random.RandomState(seed)
    count = min(max_tracks, len(eligible)) if max_tracks else len(eligible)
    selected = eligible[rng.choice(len(eligible), count, replace=False)]
    selected = selected[np.argsort(xyz[0, selected, 1])]
    ranks = np.arange(count, dtype=np.float64) / max(count - 1, 1)
    colors = colormaps["hsv"](ranks)[:, :3].astype(np.float32)
    return selected, np.rint(255 * colors).astype(np.uint8)


def load_scene(
    path: Path,
    cloud_step=1,
    max_tracks=1000,
    threshold=0.025,
    seed=0,
    roi=None,
    track_step=1,
):
    """Read either demo.py output or a dense native gallery cache."""
    with np.load(path, allow_pickle=False) as data:
        if "camera_c2w" not in data or "intrinsics" not in data:
            raise ValueError(
                "The joint viewer needs camera poses and intrinsics. Run demo.py without --no-camera."
            )
        poses, intrinsics = data["camera_c2w"], data["intrinsics"]
        if "tracks" in data:
            rgb, maps, tracks = data["rgb"], data["pointmaps"], data["tracks"]
        else:
            rgb, maps, tracks = data["images"], data["pointmaps_xyz"], data["pts3d_v0"]

    t, h, w, c = rgb.shape
    if (
        t < 2
        or c != 3
        or rgb.dtype != np.uint8
        or maps.shape != rgb.shape
        or tracks.shape != rgb.shape
    ):
        raise ValueError(
            "Expected matching RGB uint8, point maps and tracks with shape [T,H,W,3] and T >= 2."
        )
    if poses.shape not in ((t, 4, 4), (t, 3, 4)) or intrinsics.shape != (t, 3, 3):
        raise ValueError(
            "Expected one camera-to-world pose and one 3x3 intrinsic matrix per frame."
        )
    if not (
        np.isfinite(poses).all()
        and np.isfinite(intrinsics).all()
        and (intrinsics[:, (0, 1), (0, 1)] > 0).all()
    ):
        raise ValueError("Invalid camera values.")
    if cloud_step < 1 or track_step < 1 or max_tracks < 0 or threshold < 0:
        raise ValueError(
            "Strides must be positive. Track limit and threshold must be nonnegative."
        )

    # Trajectories refer to first-frame queries. Point maps use the RGB
    # colors of the corresponding frame and an independent grid stride.
    x0, y0, x1, y1 = (0, 0, w, h) if roi is None else roi
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError(f"ROI must be inside the {w} by {h} source grid.")
    query = np.arange(h * w).reshape(h, w)[::track_step, ::track_step].ravel()
    y, x = np.divmod(query, w)
    ids = query[(x >= x0) & (x < x1) & (y >= y0) & (y < y1)]
    xyz = display_points(tracks.reshape(t, -1, 3))
    if threshold:
        ids = moving_track_ids(xyz, ids, threshold)
    else:
        ids = ids[np.isfinite(xyz[:, ids]).all(axis=(0, 2))]
    ids, palette = sample_tracks(xyz, ids, max_tracks, seed)

    reference = display_points(maps[0].reshape(-1, 3))
    reference = reference[np.isfinite(reference).all(axis=1)]
    if not len(reference):
        raise ValueError("The first point map contains no finite points.")
    center = np.median(reference, axis=0)
    radius = max(
        float(np.quantile(np.linalg.norm(reference - center, axis=1), 0.9)), 1e-4
    )
    return Scene(
        rgb,
        display_points(maps[:, ::cloud_step, ::cloud_step]),
        rgb[:, ::cloud_step, ::cloud_step],
        xyz[:, ids],
        palette,
        poses,
        intrinsics,
        center,
        radius,
        ids,
    )
