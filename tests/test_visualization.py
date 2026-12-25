"""Geometry and input contracts for the gallery. No browser or GPU required."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from visualization.scene import camera_frustum_segments, load_scene, moving_track_ids


class VisualizationTest(unittest.TestCase):
    def test_frustum_intrinsics_and_camera_to_world(self):
        # Rotate 90 degrees around z, translate, then apply display (x, z, -y).
        pose = np.array([[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3]])
        intrinsics = np.array([[4, 0, 1.5], [0, 2, 0.5], [0, 0, 1]])
        edges = camera_frustum_segments(pose, intrinsics, (4, 8), depth=2)
        np.testing.assert_allclose(edges[0, 0], [1, 3, -2])
        np.testing.assert_allclose(
            edges[:4, 1], [[2, 5, -1], [2, 5, -5], [-2, 5, -5], [-2, 5, -1]]
        )

    def test_pairwise_diameter(self):
        # Query 0 only passes using the distance between frames 1 and 2.
        # Query 1 has a large box diagonal but no pair above threshold.
        xyz = np.zeros((4, 4, 3), dtype=np.float32)
        xyz[1:3, 0, :2] = [[-0.4, -0.4], [0.4, 0.4]]
        xyz[:, 1, :2] = [[0, 0.4], [0.4, 0], [0, -0.4], [-0.4, 0]]
        xyz[1, 2, 0] = 1  # Exactly at the cutoff.
        xyz[1:3, 3, 0] = [2, np.nan]
        ids = moving_track_ids(xyz, np.array([3, 1, 0, 2]), threshold=1)
        np.testing.assert_array_equal(ids, [0])

    @unittest.skipUnless(
        find_spec("matplotlib"), "Install requirements-vis.txt for colors"
    )
    def test_gallery_and_demo_formats(self):
        rgb = np.arange(2 * 3 * 4 * 3, dtype=np.uint8).reshape(2, 3, 4, 3)
        maps = rgb.astype(np.float32)
        tracks = maps.copy()
        tracks[1] += 1
        poses = np.stack([np.eye(4), np.eye(4)])
        poses[1, :3, 3] = [1, 2, 3]
        camera = {"camera_c2w": poses, "intrinsics": poses[:, :3, :3]}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.npz"
            np.savez(path, rgb=rgb, pointmaps=maps, tracks=tracks, **camera)
            settings = {"cloud_step": 2, "roi": (1, 1, 3, 2), "max_tracks": 0}
            demo = load_scene(path, **settings)
            np.savez(path, images=rgb, pointmaps_xyz=maps, pts3d_v0=tracks, **camera)
            gallery = load_scene(path, **settings)
        for key in ("rgb", "points", "colors", "tracks", "query_ids", "line_colors"):
            np.testing.assert_array_equal(getattr(demo, key), getattr(gallery, key))
        np.testing.assert_array_equal(demo.query_ids, [5, 6])
        np.testing.assert_array_equal(demo.colors, rgb[:, ::2, ::2])
        np.testing.assert_array_equal(demo.points[1, 0, 0], [36, 38, -37])
        np.testing.assert_array_equal(demo.tracks[1, 0], [52, 54, -53])
        np.testing.assert_array_equal(demo.centers[1], [1, 3, -2])

    def test_missing_camera(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "no_camera.npz"
            np.savez(path, rgb=np.zeros((2, 4, 4, 3), dtype=np.uint8))
            with self.assertRaisesRegex(ValueError, "--no-camera"):
                load_scene(path)
