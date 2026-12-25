"""Camera regression tests using synthetic rays, independent of model weights."""

import unittest

import torch

from sift4d.camera import process_ray_pose_estimation


class CameraTest(unittest.TestCase):
    def test_camera_to_world_and_pixel_intrinsics(self):
        # The ray grid is smaller than the full image, including its aspect ratio.
        rows, cols = 10, 14
        height, width = 480, 640
        y, x = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
        x = ((x + 0.5) / cols - 0.5) * width / 420
        y = ((y + 0.5) / rows - 0.5) * height / 530
        camera_dirs = torch.stack((x, y, torch.ones_like(x)), dim=-1)
        rotations = torch.stack(
            [
                torch.eye(3),
                torch.tensor([[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]]),
                torch.tensor([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]),
            ]
        )
        origins = torch.tensor([[1.0, 2, 3], [-2.0, 0, 1], [0.0, -1, -2]])
        world_dirs = torch.einsum("tij,hwj->thwi", rotations, camera_dirs)
        world_origins = origins[:, None, None].expand_as(world_dirs)
        rays = torch.cat((world_dirs, world_origins), dim=-1)[None]
        # Invalid depths must be ignored even if the predicted origin is extreme.
        rays[:, :, 0, 0, 2] = 0
        rays[:, :, 0, 0, 3:] = 1000
        original = rays.clone()
        confidence = torch.zeros_like(rays[..., 0])
        with (
            torch.random.fork_rng(devices=[]),
            torch.autocast("cpu", dtype=torch.bfloat16),
        ):
            torch.manual_seed(13)
            poses, intrinsics = process_ray_pose_estimation(
                rays, confidence, height, width
            )

        expected = torch.eye(4).repeat(1, 3, 1, 1)
        expected[0, :, :3, :3] = rotations
        expected[0, :, :3, 3] = origins
        calibration = torch.tensor([[420.0, 0, 320], [0, 530, 240], [0, 0, 1]])
        torch.testing.assert_close(poses, expected, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(
            intrinsics, calibration.expand(1, 3, 3, 3), atol=1e-3, rtol=2e-5
        )
        torch.testing.assert_close(rays, original)

    def test_too_few_rays(self):
        rays = torch.ones(1, 1, 2, 3, 6)
        with self.assertRaisesRegex(ValueError, "at least 8 rays"):
            process_ray_pose_estimation(rays, torch.ones_like(rays[..., 0]), 64, 64)


if __name__ == "__main__":
    unittest.main()
