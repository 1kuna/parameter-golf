from __future__ import annotations

import unittest

import torch

from src.chunk_modulation import CompletedChunkModulation, CompletedChunkModulationConfig


class CompletedChunkModulationTests(unittest.TestCase):
    def test_zero_init_outputs_are_zero(self) -> None:
        torch.manual_seed(0)
        module = CompletedChunkModulation(8, CompletedChunkModulationConfig(chunk_size=4))
        x = torch.randn(2, 10, 8)

        scale, shift = module(x)

        self.assertEqual(tuple(scale.shape), (2, 10, 8))
        self.assertEqual(tuple(shift.shape), (2, 10, 8))
        self.assertTrue(torch.count_nonzero(scale) == 0)
        self.assertTrue(torch.count_nonzero(shift) == 0)

    def test_input_only_zero_init_outputs_are_zero(self) -> None:
        torch.manual_seed(0)
        module = CompletedChunkModulation(
            8,
            CompletedChunkModulationConfig(chunk_size=4, recurrence_type="input_only"),
        )
        x = torch.randn(2, 10, 8)

        scale, shift = module(x)

        self.assertEqual(tuple(scale.shape), (2, 10, 8))
        self.assertEqual(tuple(shift.shape), (2, 10, 8))
        self.assertTrue(torch.count_nonzero(scale) == 0)
        self.assertTrue(torch.count_nonzero(shift) == 0)

    def test_prefix_causality_ignores_future_chunks(self) -> None:
        torch.manual_seed(1)
        module = CompletedChunkModulation(8, CompletedChunkModulationConfig(chunk_size=4))
        x = torch.randn(2, 12, 8)
        x_future_changed = x.clone()
        x_future_changed[:, 8:] = torch.randn_like(x_future_changed[:, 8:]) * 6.0

        scale, shift = module(x)
        scale_future_changed, shift_future_changed = module(x_future_changed)

        self.assertTrue(torch.allclose(scale[:, :8], scale_future_changed[:, :8], atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(shift[:, :8], shift_future_changed[:, :8], atol=1e-6, rtol=1e-6))

    def test_input_only_prefix_causality_ignores_future_chunks(self) -> None:
        torch.manual_seed(1)
        module = CompletedChunkModulation(
            8,
            CompletedChunkModulationConfig(chunk_size=4, recurrence_type="input_only"),
        )
        x = torch.randn(2, 12, 8)
        x_future_changed = x.clone()
        x_future_changed[:, 8:] = torch.randn_like(x_future_changed[:, 8:]) * 6.0

        scale, shift = module(x)
        scale_future_changed, shift_future_changed = module(x_future_changed)

        self.assertTrue(torch.allclose(scale[:, :8], scale_future_changed[:, :8], atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(shift[:, :8], shift_future_changed[:, :8], atol=1e-6, rtol=1e-6))


if __name__ == "__main__":
    unittest.main()
