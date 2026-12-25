"""CPU regression tests. No checkpoint, network access or GPU required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from torch import nn

from sift4d import SIFT4D, load_images, load_model, predict
from sift4d.decoder import MotionDecoder
from sift4d.encoder import VideoTransformer
from sift4d.heads import DualDPT, GSDPTHead


class SmallModel(SIFT4D):
    """Run the full sequence of operations with fewer channels and blocks."""

    def __init__(self):
        nn.Module.__init__(self)
        self.aggregator = VideoTransformer(64, 4, (3, 5, 7, 9), 1)
        self.head = DualDPT(128, features=32, out_channels=(16, 32, 64, 64))
        self.motion_decoder = MotionDecoder(64, 4)
        self.motion_head = GSDPTHead(64, features=32, out_channels=(16, 32, 64, 64))


class InferenceTest(unittest.TestCase):
    def test_model_schema(self):
        with torch.device("meta"):
            model = SIFT4D()
        state = model.state_dict()
        self.assertEqual(len(state), 968)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1_359_468_898)
        self.assertEqual(
            {k.split(".")[0] for k in state},
            {"aggregator", "head", "motion_decoder", "motion_head"},
        )

    def test_rgb_order_resize_and_range(self):
        with tempfile.TemporaryDirectory() as root:
            blue = Path(root) / "blue.png"
            Image.new("RGB", (1280, 720), "blue").save(blue)
            images = load_images([blue, Image.new("RGB", (1280, 720), "red")])
        self.assertEqual(images.shape, (1, 2, 3, 280, 504))
        self.assertEqual(images.dtype, torch.float32)
        torch.testing.assert_close(
            images[0, :, :, 0, 0], torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        )

    def test_two_stage_resampling(self):
        image = Image.fromarray(
            np.random.default_rng(0).integers(256, size=(71, 121, 3), dtype=np.uint8)
        )
        resized = image.resize((84, 49), Image.Resampling.LANCZOS)
        expected = np.array(resized.resize((84, 42), Image.Resampling.LANCZOS))
        actual = load_images([image], size=84)[0, 0].permute(1, 2, 0)
        np.testing.assert_array_equal((actual.numpy() * 255).round(), expected)

    def test_roundtrip_and_self_motion(self):
        torch.manual_seed(10)
        model = SmallModel().eval()
        images = torch.rand(1, 3, 3, 42, 56)
        offsets = []
        hook = model.motion_head.register_forward_hook(
            lambda module, args, result: offsets.append(result[0][0, 0])
        )
        out = predict(model, images, estimate_camera=False)
        hook.remove()
        self.assertEqual(out["tracks"].shape, (3, 42, 56, 3))
        self.assertEqual(out["depth"].shape, (3, 42, 56))
        self.assertTrue(all(torch.isfinite(t).all() for t in out.values()))
        torch.testing.assert_close(
            out["tracks"], out["pointmaps"][0] + torch.stack(offsets)
        )
        self.assertGreater(offsets[0].abs().max().item(), 0)

        with (
            tempfile.TemporaryDirectory() as folder,
            patch("sift4d.model.SIFT4D", SmallModel),
        ):
            path = str(Path(folder) / "weights.safetensors")
            weights = {name: t.clone() for name, t in model.state_dict().items()}
            save_file(weights, path)
            replay = predict(load_model(path, "cpu"), images, estimate_camera=False)
            torch.testing.assert_close(replay, out, rtol=0, atol=0)
            del weights[next(iter(weights))]
            save_file(weights, str(Path(folder) / "incomplete.safetensors"))
            with self.assertRaisesRegex(RuntimeError, "Missing key"):
                load_model(Path(folder) / "incomplete.safetensors", "cpu")


if __name__ == "__main__":
    unittest.main()
