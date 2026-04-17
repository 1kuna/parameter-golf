from __future__ import annotations

import unittest

import torch

from src.lao import AttentionPrior, LAO, LAOConfig, materialize_lao_bias


def _grad_norm(params: list[torch.nn.Parameter]) -> float:
    total = 0.0
    for param in params:
        if param.grad is not None:
            total += float(param.grad.float().pow(2).sum().item())
    return total ** 0.5


class LAOModuleTests(unittest.TestCase):
    def test_attention_prior_contract_is_factored_only(self) -> None:
        self.assertEqual(
            tuple(AttentionPrior.__dataclass_fields__),
            ("q_lao", "k_lao", "chunk_assignment", "chunk_offsets", "score_scale", "bias_softcap"),
        )

    def test_shapes_determinism_and_zero_init(self) -> None:
        torch.manual_seed(0)
        lao = LAO(model_dim=12, config=LAOConfig(chunk_size=4, d_kq=3, d_lao=6, smoothing_steps=1, num_heads=2))
        x = torch.randn(2, 10, 12)

        prior_a = lao(x)
        prior_b = lao(x)

        self.assertEqual(tuple(prior_a.q_lao.shape), (2, 10, 2, 3))
        self.assertEqual(tuple(prior_a.k_lao.shape), (2, 3, 2, 3))
        self.assertEqual(tuple(prior_a.chunk_assignment.shape), (10,))
        self.assertEqual(prior_a.chunk_offsets, (0, 4, 8, 10))
        self.assertAlmostEqual(prior_a.score_scale, 1.0 / (6**0.5))
        self.assertEqual(prior_a.bias_softcap, 0.0)
        self.assertTrue(torch.equal(prior_a.chunk_assignment, torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2])))
        self.assertTrue(torch.allclose(prior_a.q_lao, prior_b.q_lao))
        self.assertTrue(torch.allclose(prior_a.k_lao, prior_b.k_lao))
        self.assertFalse(torch.isnan(prior_a.q_lao).any())
        self.assertFalse(torch.isnan(prior_a.k_lao).any())
        self.assertLessEqual(sum(param.numel() for param in lao.parameters()), 1_000_000)
        self.assertTrue(torch.count_nonzero(prior_a.k_lao) == 0)
        self.assertTrue(torch.count_nonzero(materialize_lao_bias(prior_a)) == 0)

    def test_pool_chunk_summaries_averages_partial_final_chunk(self) -> None:
        lao = LAO(model_dim=2, config=LAOConfig(chunk_size=4, d_kq=2, d_lao=4, smoothing_steps=0, num_heads=1))
        x = torch.tensor(
            [
                [
                    [0.0, 0.0],
                    [2.0, 4.0],
                    [4.0, 8.0],
                    [6.0, 12.0],
                    [8.0, 16.0],
                    [10.0, 20.0],
                ]
            ]
        )

        pooled = lao._pool_chunk_summaries(x)

        expected = torch.tensor([[[3.0, 6.0], [9.0, 18.0]]])
        self.assertTrue(torch.allclose(pooled, expected))

    def test_step1_then_step2_gradient_contract(self) -> None:
        torch.manual_seed(1)
        lao = LAO(model_dim=16, config=LAOConfig(chunk_size=4, d_kq=4, d_lao=8, smoothing_steps=1, num_heads=2))
        x = torch.randn(2, 12, 16)
        target = torch.randn(2, 2, 12, 12)

        prior = lao(x)
        loss = (materialize_lao_bias(prior) * target).sum()
        loss.backward()

        groups = lao.parameter_groups()
        step1 = {name: _grad_norm(params) for name, params in groups.items()}
        self.assertGreater(step1["zero_init_projection"], 1e-6)
        self.assertLess(step1["query_projection"], 1e-10)
        self.assertLess(step1["pooling"], 1e-10)
        self.assertLess(step1["smoothing"], 1e-10)

        opt = torch.optim.SGD(groups["zero_init_projection"], lr=0.1)
        opt.step()
        opt.zero_grad(set_to_none=True)
        lao.zero_grad(set_to_none=True)

        prior = lao(x)
        loss = (materialize_lao_bias(prior) * target).sum()
        loss.backward()

        step2 = {name: _grad_norm(params) for name, params in groups.items()}
        self.assertGreater(step2["zero_init_projection"], 1e-6)
        self.assertGreater(step2["query_projection"], 1e-6)
        self.assertGreater(step2["pooling"], 1e-6)
        self.assertLess(step2["smoothing"], 1e-10)


if __name__ == "__main__":
    unittest.main()
