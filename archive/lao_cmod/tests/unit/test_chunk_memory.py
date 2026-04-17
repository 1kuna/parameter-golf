from __future__ import annotations

import unittest

import torch

from src.chunk_memory import CompletedChunkMemory, CompletedChunkMemoryConfig


def _grad_norm(params: list[torch.nn.Parameter]) -> float:
    total = 0.0
    for param in params:
        if param.grad is not None:
            total += float(param.grad.float().pow(2).sum().item())
    return total ** 0.5


class CompletedChunkMemoryTests(unittest.TestCase):
    def test_zero_init_output_is_zero(self) -> None:
        torch.manual_seed(0)
        module = CompletedChunkMemory(8, CompletedChunkMemoryConfig(chunk_size=4, d_mem=2, num_heads=2))
        x = torch.randn(2, 10, 8)

        y = module(x)

        self.assertEqual(tuple(y.shape), (2, 10, 8))
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(torch.count_nonzero(y) == 0)

    def test_multi_slot_zero_init_output_is_zero(self) -> None:
        torch.manual_seed(0)
        module = CompletedChunkMemory(8, CompletedChunkMemoryConfig(chunk_size=4, d_mem=2, num_heads=2, num_slots=3))
        x = torch.randn(2, 10, 8)

        y = module(x)

        self.assertEqual(tuple(y.shape), (2, 10, 8))
        self.assertTrue(torch.count_nonzero(y) == 0)

    def test_prefix_causality_ignores_future_chunks(self) -> None:
        module = CompletedChunkMemory(2, CompletedChunkMemoryConfig(chunk_size=4, d_mem=2, num_heads=1))
        with torch.no_grad():
            eye = torch.eye(2)
            module.q_proj.weight.copy_(eye)
            module.k_proj.weight.copy_(eye)
            module.v_proj.weight.copy_(eye)
            module.out_proj.weight.copy_(eye)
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

        y = module(x)
        y_future_changed = module(x_future_changed)

        self.assertTrue(torch.allclose(y[:, :8], y_future_changed[:, :8], atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.count_nonzero(y[:, :4]) == 0)

    def test_gradient_warmup_respects_zero_init_output_projection(self) -> None:
        torch.manual_seed(1)
        module = CompletedChunkMemory(8, CompletedChunkMemoryConfig(chunk_size=4, d_mem=2, num_heads=2))
        x = torch.randn(2, 12, 8)
        target = torch.randn(2, 12, 8)

        loss = (module(x) * target).sum()
        loss.backward()

        groups = module.parameter_groups()
        step1 = {name: _grad_norm(params) for name, params in groups.items()}
        self.assertGreater(step1["zero_init_output_projection"], 1e-6)
        self.assertLess(step1["query_projection"], 1e-10)
        self.assertLess(step1["slot_embeddings"], 1e-10)
        self.assertLess(step1["key_projection"], 1e-10)
        self.assertLess(step1["value_projection"], 1e-10)

        opt = torch.optim.SGD(groups["zero_init_output_projection"], lr=0.1)
        opt.step()
        opt.zero_grad(set_to_none=True)
        module.zero_grad(set_to_none=True)

        loss = (module(x) * target).sum()
        loss.backward()

        step2 = {name: _grad_norm(params) for name, params in groups.items()}
        self.assertGreater(step2["zero_init_output_projection"], 1e-6)
        self.assertGreater(step2["query_projection"], 1e-6)
        self.assertGreater(step2["slot_embeddings"], 1e-6)
        self.assertGreater(step2["key_projection"], 1e-6)
        self.assertGreater(step2["value_projection"], 1e-6)

    def test_multi_slot_prefix_causality_ignores_future_chunks(self) -> None:
        module = CompletedChunkMemory(2, CompletedChunkMemoryConfig(chunk_size=4, d_mem=2, num_heads=1, num_slots=2))
        with torch.no_grad():
            eye = torch.eye(2)
            module.q_proj.weight.copy_(eye)
            module.slot_embeddings.zero_()
            module.k_proj.weight.copy_(eye)
            module.v_proj.weight.copy_(eye)
            module.out_proj.weight.copy_(eye)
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

        y = module(x)
        y_future_changed = module(x_future_changed)

        self.assertTrue(torch.allclose(y[:, :8], y_future_changed[:, :8], atol=1e-6, rtol=1e-6))

    def test_slot_attention_zero_init_output_is_zero(self) -> None:
        torch.manual_seed(0)
        module = CompletedChunkMemory(
            8,
            CompletedChunkMemoryConfig(chunk_size=4, d_mem=2, num_heads=2, num_slots=2, pooling_type="slot_attn"),
        )
        x = torch.randn(2, 10, 8)

        y = module(x)

        self.assertEqual(tuple(y.shape), (2, 10, 8))
        self.assertTrue(torch.count_nonzero(y) == 0)

    def test_slot_attention_prefix_causality_ignores_future_chunks(self) -> None:
        torch.manual_seed(0)
        module = CompletedChunkMemory(
            8,
            CompletedChunkMemoryConfig(chunk_size=4, d_mem=2, num_heads=2, num_slots=2, pooling_type="slot_attn"),
        )
        x = torch.randn(2, 12, 8)
        x_future_changed = x.clone()
        x_future_changed[:, 8:] = torch.randn_like(x_future_changed[:, 8:]) * 7.0

        y = module(x)
        y_future_changed = module(x_future_changed)

        self.assertTrue(torch.allclose(y[:, :8], y_future_changed[:, :8], atol=1e-6, rtol=1e-6))


if __name__ == "__main__":
    unittest.main()
