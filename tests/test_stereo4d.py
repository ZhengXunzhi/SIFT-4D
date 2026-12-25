"""Run with python -m unittest discover -s tests -p test_stereo4d.py."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from stereo4d.data import frame_ids, load_window, read_manifest
from stereo4d.metrics import sample_tracks, score_tracks, summarize


class TestStereo4D(unittest.TestCase):
    def test_equal_clip_weight(self):
        # A large clip and a small clip get the same weight.
        def sample(n, error):
            return {
                "num_query_tracks": n,
                "all": {"apd": 0.5, "epe": error},
                "motion": {"apd": 0.6, "epe": 2 * error},
                "motion_displacement_epe": error,
                "zero_motion_displacement_epe": 2.0,
            }

        result = summarize([sample(1, 0.5), sample(9, 1.5)])
        self.assertEqual(result["all_clips_all_tracks"]["epe"], 1.0)
        self.assertEqual(result["motion_clips_motion_tracks"]["epe"], 2.0)
        self.assertEqual(result["motion_displacement"]["relative_gain_over_zero"], 0.5)

    def test_shared_scale_and_displacement(self):
        # The static majority sets the scale. A constant dynamic position bias
        # should disappear in displacement, including the time-zero prediction.
        gt = np.zeros((3, 3, 3))
        gt[:, :, 2] = 4
        gt[:, 0, 0] = [0, 1, 2]
        pred = gt / 2
        pred[:, 0, 0] += 0.25
        labels = [True, False, False]
        result = score_tracks(pred, gt, labels)
        self.assertEqual(result["global_scale"], 2)
        self.assertAlmostEqual(result["all"]["epe"], 0.5 / 3)
        self.assertEqual(result["motion"]["apd"], 0.5)
        self.assertEqual(result["motion"]["epe"], 0.5)
        self.assertEqual(result["motion_displacement_epe"], 0)
        self.assertEqual(result["zero_motion_displacement_epe"], 1.5)
        pred[1, 0, 0] = np.nan
        with self.assertRaises(FloatingPointError):
            score_tracks(pred, gt, labels)
        gt[1, 0, 0] = np.nan
        self.assertEqual(score_tracks(pred, gt, labels)["motion"]["num_entries"], 2)

    def test_window_original_ids_projection_and_dense_sampling(self):
        import torch

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "windows.csv"
            manifest.write_text(
                "clip_id,start_frame,frame_step,num_frames,manual_group\n"
                "synthetic01_1,2,1,24,object_motion\n",
                encoding="utf-8",
            )
            row = read_manifest(manifest)[0]
            uid = row["clip_id"]
            ids = frame_ids(row)
            np.testing.assert_array_equal(ids, np.arange(2, 26))
            folder = root / uid
            frames = root / "rgb" / uid / "frames"
            folder.mkdir()
            frames.mkdir(parents=True)
            for t in range(len(ids)):
                Image.new("RGB", (12, 8)).save(frames / f"{t:05d}.jpg")
            (folder / "meta.json").write_text(json.dumps({"frame_ids": ids.tolist()}))
            labels = folder / "motion_tracks.npz"
            np.savez(labels, frame_ids=ids, motion_track_ids=[1])
            # Track 0 has no anchor, 1 moves, 2 is static, 3 has no later
            # observation and 4 starts outside the frame.
            poses = np.repeat(np.eye(4)[None], ids[-1] + 1, axis=0)
            poses[:, 0, 3] = np.arange(len(poses)) - ids[0] + 1
            np.savez(
                folder / f"{uid}.npz",
                camera2world=poses,
                timestamps=np.arange(len(poses)),
                track_lengths=[1, 2, 2, 1, 2],
                track_indices=ids[[1, 0, 2, 0, 1, 0, 0, 1]],
                track_coordinates=[
                    [1, 0, 1],
                    [1, 0, 1],
                    [2, 0, 1],
                    [0.75, 0, 1],
                    [0.75, 0, 1],
                    [1, 0, 1],
                    [100, 0, 1],
                    [1, 0, 1],
                ],
            )
            window = load_window(root, root, row, root / "rgb")
            np.testing.assert_array_equal(window.motion, [True, False])
            np.testing.assert_array_equal(window.gt[2, 0], [1, 0, 1])
            self.assertTrue(np.isnan(window.gt[1, 0]).all())
            dense = torch.arange(24 * 4 * 6 * 3).reshape(24, 4, 6, 3)
            sparse = sample_tracks(dense, window)
            np.testing.assert_array_equal(sparse, dense[:, 2, [3, 1], :].numpy())
            np.savez(labels, frame_ids=ids + 1, motion_track_ids=[1])
            with self.assertRaisesRegex(ValueError, "manifest disagree"):
                load_window(root, root, row, root / "rgb")


if __name__ == "__main__":
    unittest.main()
