from __future__ import annotations

import unittest

import torch

from src.chunk_memory_attention import (
    CompletedChunkAttentionMemoryConfig,
    CompletedChunkAttentionMemoryModule,
    completed_chunk_memory_attention,
)


class CompletedChunkAttentionMemoryTests(unittest.TestCase):
    def test_module_shapes_are_finite(self) -> None:
        torch.manual_seed(0)
        module = CompletedChunkAttentionMemoryModule(
            8, CompletedChunkAttentionMemoryConfig(chunk_size=4, num_heads=2, head_dim=4, num_slots=3)
        )
        x = torch.randn(2, 10, 8)

        memory = module(x)

        self.assertEqual(tuple(memory.k.shape), (2, 2, 9, 4))
        self.assertEqual(tuple(memory.v.shape), (2, 2, 9, 4))
        self.assertEqual(tuple(memory.token_chunk_assignment.shape), (10,))
        self.assertEqual(tuple(memory.memory_chunk_assignment.shape), (9,))
        self.assertTrue(torch.isfinite(memory.k).all())
        self.assertTrue(torch.isfinite(memory.v).all())

    def test_prefix_causality_ignores_future_chunks(self) -> None:
        module = CompletedChunkAttentionMemoryModule(
            2, CompletedChunkAttentionMemoryConfig(chunk_size=4, num_heads=1, head_dim=2, num_slots=2)
        )
        with torch.no_grad():
            eye = torch.eye(2)
            module.slot_embeddings.zero_()
            module.k_proj.weight.copy_(eye)
            module.v_proj.weight.copy_(eye)
        x = torch.tensor(
            [
                [
                    [1.0, 0.0],
                    [1.0, 0.0],
                    [1.0, 0.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [0.0, 1.0],
                    [0.0, 1.0],
                    [0.0, 1.0],
                    [2.0, 2.0],
                    [2.0, 2.0],
                    [2.0, 2.0],
                    [2.0, 2.0],
                ]
            ]
        )
        x_future_changed = x.clone()
        x_future_changed[:, 8:] = torch.tensor([[[9.0, -3.0]]]).expand_as(x_future_changed[:, 8:])
        q = x.unsqueeze(1)
        q_future_changed = x_future_changed.unsqueeze(1)
        zeros = torch.zeros_like(q)

        y = completed_chunk_memory_attention(q, zeros, zeros, module(x), enable_gqa=False)
        y_future_changed = completed_chunk_memory_attention(
            q_future_changed, zeros, zeros, module(x_future_changed), enable_gqa=False
        )

        self.assertTrue(torch.allclose(y[:, :, :8], y_future_changed[:, :, :8], atol=1e-6, rtol=1e-6))


if __name__ == "__main__":
    unittest.main()
