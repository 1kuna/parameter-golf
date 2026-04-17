from __future__ import annotations

import unittest

import torch

from src.chunk_recurrent_memory import CompletedChunkRecurrentMemory, CompletedChunkRecurrentMemoryConfig


class CompletedChunkRecurrentMemoryTests(unittest.TestCase):
    def test_zero_init_output_is_zero(self) -> None:
        torch.manual_seed(0)
        module = CompletedChunkRecurrentMemory(8, CompletedChunkRecurrentMemoryConfig(chunk_size=4, d_mem=2, num_heads=2))
        x = torch.randn(2, 10, 8)

        y = module(x)

        self.assertEqual(tuple(y.shape), (2, 10, 8))
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(torch.count_nonzero(y) == 0)

    def test_prefix_causality_ignores_future_chunks(self) -> None:
        torch.manual_seed(1)
        module = CompletedChunkRecurrentMemory(8, CompletedChunkRecurrentMemoryConfig(chunk_size=4, d_mem=2, num_heads=2))
        x = torch.randn(2, 12, 8)
        x_future_changed = x.clone()
        x_future_changed[:, 8:] = torch.randn_like(x_future_changed[:, 8:]) * 5.0

        y = module(x)
        y_future_changed = module(x_future_changed)

        self.assertTrue(torch.allclose(y[:, :8], y_future_changed[:, :8], atol=1e-6, rtol=1e-6))


if __name__ == "__main__":
    unittest.main()
