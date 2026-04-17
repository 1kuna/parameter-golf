from __future__ import annotations

import unittest

import torch

from src.chunk_recurrent_memory import CompletedChunkRecurrentState, CompletedChunkRecurrentStateConfig


class CompletedChunkRecurrentStateTests(unittest.TestCase):
    def test_zero_init_output_is_zero(self) -> None:
        torch.manual_seed(0)
        module = CompletedChunkRecurrentState(8, CompletedChunkRecurrentStateConfig(chunk_size=4))
        x = torch.randn(2, 10, 8)

        y = module(x)

        self.assertEqual(tuple(y.shape), (2, 10, 8))
        self.assertTrue(torch.count_nonzero(y) == 0)

    def test_prefix_causality_ignores_future_chunks(self) -> None:
        torch.manual_seed(1)
        module = CompletedChunkRecurrentState(8, CompletedChunkRecurrentStateConfig(chunk_size=4))
        x = torch.randn(2, 12, 8)
        x_future_changed = x.clone()
        x_future_changed[:, 8:] = torch.randn_like(x_future_changed[:, 8:]) * 6.0

        y = module(x)
        y_future_changed = module(x_future_changed)

        self.assertTrue(torch.allclose(y[:, :8], y_future_changed[:, :8], atol=1e-6, rtol=1e-6))


if __name__ == "__main__":
    unittest.main()
