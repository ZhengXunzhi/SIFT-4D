"""Regression tests for the mixed-precision encoder."""

import unittest
from unittest.mock import patch

import torch

from sift4d.attention import Attention, patch_grid, rotary_table
from sift4d.encoder import TorchSwiGLU, make_swiglu


class PrecisionTest(unittest.TestCase):
    def test_rotary_table_follows_query_dtype(self):
        attention = Attention(64, 4).eval()
        positions = patch_grid(2, 3, "cpu")[None]
        observed = []
        attention.q_norm.register_forward_hook(
            lambda module, inputs, output: observed.append(output.dtype)
        )
        with (
            torch.inference_mode(),
            torch.autocast("cpu", dtype=torch.bfloat16),
            patch("sift4d.attention.rotary_table", wraps=rotary_table) as table,
        ):
            attention(torch.rand(1, 6, 64), positions, 3)
        self.assertEqual(table.call_args.args[-1], observed[0])

    def test_swiglu_backends_share_weights(self):
        with patch("sift4d.encoder._XFormersSwiGLU", None):
            fallback = make_swiglu(64)
        self.assertIsInstance(fallback, TorchSwiGLU)
        with patch("sift4d.encoder._XFormersSwiGLU") as factory:
            self.assertIs(make_swiglu(64), factory.return_value)
            factory.assert_called_once_with(
                in_features=64, hidden_features=176, out_features=64, bias=True
            )
        active = make_swiglu(64)
        active.load_state_dict(fallback.state_dict(), strict=True)
        x = torch.randn(2, 7, 64)
        torch.testing.assert_close(active(x), fallback(x))


if __name__ == "__main__":
    unittest.main()
