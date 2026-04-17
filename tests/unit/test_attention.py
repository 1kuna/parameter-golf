from __future__ import annotations

import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from src.lao import (
    AttentionPrior,
    LAO,
    LAOConfig,
    lao_attention,
    lao_attention_chunk_oracle,
    lao_attention_exact,
    lao_attention_from_chunk_scores,
    lao_chunk_scores,
    lao_custom_op_requested,
    materialize_lao_bias,
)


class LAOAttentionTests(unittest.TestCase):
    def test_attention_output_is_finite(self) -> None:
        torch.manual_seed(3)
        lao = LAO(model_dim=16, config=LAOConfig(chunk_size=4, d_kq=4, d_lao=8, smoothing_steps=1, num_heads=4))
        x = torch.randn(2, 8, 16)
        q = torch.randn(2, 4, 8, 4)
        k = torch.randn(2, 2, 8, 4)
        v = torch.randn(2, 2, 8, 4)

        y = lao_attention(q, k, v, lao(x), enable_gqa=True)

        self.assertEqual(tuple(y.shape), (2, 4, 8, 4))
        self.assertTrue(torch.isfinite(y).all())

    def test_zero_init_bias_matches_baseline_attention(self) -> None:
        torch.manual_seed(4)
        lao = LAO(model_dim=16, config=LAOConfig(chunk_size=4, d_kq=4, d_lao=8, smoothing_steps=1, num_heads=4))
        x = torch.randn(2, 8, 16)
        q = torch.randn(2, 4, 8, 4)
        k = torch.randn(2, 2, 8, 4)
        v = torch.randn(2, 2, 8, 4)

        expected = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True, enable_gqa=True)
        actual = lao_attention(q, k, v, lao(x), enable_gqa=True)

        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-5))

    def test_chunk_scores_factorization_matches_dense_bias(self) -> None:
        torch.manual_seed(5)
        lao = LAO(model_dim=16, config=LAOConfig(chunk_size=4, d_kq=4, d_lao=8, smoothing_steps=1, num_heads=4))
        x = torch.randn(2, 8, 16)
        prior = lao(x)

        chunk_scores = lao_chunk_scores(prior, dtype=torch.float32)
        dense_bias = materialize_lao_bias(prior, dtype=torch.float32)
        by_position = chunk_scores.index_select(-1, prior.chunk_assignment)
        query_chunk = prior.chunk_assignment.view(1, 1, -1, 1)
        key_chunk = prior.chunk_assignment.view(1, 1, 1, -1)
        reconstructed = by_position.masked_fill(key_chunk >= query_chunk, 0.0)

        self.assertEqual(tuple(chunk_scores.shape), (2, 4, 8, 2))
        self.assertTrue(torch.allclose(reconstructed, dense_bias, atol=1e-6, rtol=1e-5))

    def test_chunk_scores_use_d_lao_temperature(self) -> None:
        q_lao = torch.ones(1, 4, 1, 2, dtype=torch.float32)
        k_lao = torch.ones(1, 1, 1, 2, dtype=torch.float32)
        prior = AttentionPrior(
            q_lao=q_lao,
            k_lao=k_lao,
            chunk_assignment=torch.zeros(4, dtype=torch.long),
            chunk_offsets=(0, 4),
            score_scale=0.25,
        )

        actual = lao_chunk_scores(prior, dtype=torch.float32)

        self.assertTrue(torch.allclose(actual, torch.full((1, 1, 4, 1), 0.5)))

    def test_chunk_scores_softcap_only_affects_lao_bias(self) -> None:
        q_lao = torch.full((1, 4, 1, 2), 3.0, dtype=torch.float32)
        k_lao = torch.full((1, 1, 1, 2), 3.0, dtype=torch.float32)
        prior = AttentionPrior(
            q_lao=q_lao,
            k_lao=k_lao,
            chunk_assignment=torch.zeros(4, dtype=torch.long),
            chunk_offsets=(0, 4),
            score_scale=1.0,
            bias_softcap=2.0,
        )

        actual = lao_chunk_scores(prior, dtype=torch.float32)
        expected = 2.0 * torch.tanh(torch.full((1, 1, 4, 1), 18.0) / 2.0)

        self.assertTrue(torch.allclose(actual, expected))

    def test_chunk_oracle_matches_explicit_lao_attention(self) -> None:
        torch.manual_seed(6)
        lao = LAO(model_dim=16, config=LAOConfig(chunk_size=4, d_kq=4, d_lao=8, smoothing_steps=1, num_heads=4))
        x = torch.randn(2, 8, 16)
        q = torch.randn(2, 4, 8, 4)
        k = torch.randn(2, 2, 8, 4)
        v = torch.randn(2, 2, 8, 4)
        prior = lao(x)

        expected = lao_attention(q, k, v, prior, enable_gqa=True)
        actual = lao_attention_chunk_oracle(q, k, v, prior, enable_gqa=True)

        self.assertTrue(torch.allclose(actual, expected, atol=1e-5, rtol=1e-5))

    def test_chunk_score_api_matches_explicit_lao_attention(self) -> None:
        torch.manual_seed(8)
        lao = LAO(model_dim=16, config=LAOConfig(chunk_size=4, d_kq=4, d_lao=8, smoothing_steps=1, num_heads=4))
        x = torch.randn(2, 8, 16)
        q = torch.randn(2, 4, 8, 4)
        k = torch.randn(2, 2, 8, 4)
        v = torch.randn(2, 2, 8, 4)
        prior = lao(x)

        expected = lao_attention(q, k, v, prior, enable_gqa=True)
        actual = lao_attention_from_chunk_scores(
            q,
            k,
            v,
            lao_chunk_scores(prior, dtype=torch.float32),
            prior.chunk_assignment,
            prior.chunk_offsets,
            enable_gqa=True,
        )

        self.assertTrue(torch.allclose(actual, expected, atol=1e-5, rtol=1e-5))

    def test_chunk_oracle_gradients_match_explicit_attention(self) -> None:
        torch.manual_seed(7)
        chunk_assignment = torch.arange(8, dtype=torch.long) // 4
        chunk_offsets = (0, 4, 8)

        def make_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            q = torch.randn(2, 4, 8, 4, dtype=torch.float32, requires_grad=True)
            k = torch.randn(2, 4, 8, 4, dtype=torch.float32, requires_grad=True)
            v = torch.randn(2, 4, 8, 4, dtype=torch.float32, requires_grad=True)
            q_lao = torch.randn(2, 8, 4, 4, dtype=torch.float32, requires_grad=True)
            k_lao = torch.randn(2, 2, 4, 4, dtype=torch.float32, requires_grad=True)
            return q, k, v, q_lao, k_lao

        q_ref, k_ref, v_ref, q_lao_ref, k_lao_ref = make_inputs()
        q_test = q_ref.detach().clone().requires_grad_(True)
        k_test = k_ref.detach().clone().requires_grad_(True)
        v_test = v_ref.detach().clone().requires_grad_(True)
        q_lao_test = q_lao_ref.detach().clone().requires_grad_(True)
        k_lao_test = k_lao_ref.detach().clone().requires_grad_(True)

        ref_prior = AttentionPrior(
            q_lao=q_lao_ref,
            k_lao=k_lao_ref,
            chunk_assignment=chunk_assignment,
            chunk_offsets=chunk_offsets,
        )
        test_prior = AttentionPrior(
            q_lao=q_lao_test,
            k_lao=k_lao_test,
            chunk_assignment=chunk_assignment,
            chunk_offsets=chunk_offsets,
        )

        ref_loss = lao_attention(q_ref, k_ref, v_ref, ref_prior).square().mean()
        test_loss = lao_attention_chunk_oracle(q_test, k_test, v_test, test_prior).square().mean()

        ref_grads = torch.autograd.grad(ref_loss, (q_ref, k_ref, v_ref, q_lao_ref, k_lao_ref))
        test_grads = torch.autograd.grad(test_loss, (q_test, k_test, v_test, q_lao_test, k_lao_test))

        self.assertTrue(torch.allclose(test_loss, ref_loss, atol=1e-6, rtol=1e-6))
        for ref_grad, test_grad in zip(ref_grads, test_grads):
            self.assertTrue(torch.allclose(test_grad, ref_grad, atol=1e-5, rtol=1e-5))

    def test_custom_op_matches_explicit_attention(self) -> None:
        torch.manual_seed(9)
        lao = LAO(model_dim=16, config=LAOConfig(chunk_size=4, d_kq=4, d_lao=8, smoothing_steps=1, num_heads=4))
        x = torch.randn(2, 8, 16)
        q = torch.randn(2, 4, 8, 4)
        k = torch.randn(2, 2, 8, 4)
        v = torch.randn(2, 2, 8, 4)
        prior = lao(x)

        expected = lao_attention(q, k, v, prior, enable_gqa=True)
        actual = lao_attention_exact(
            q,
            k,
            v,
            lao_chunk_scores(prior, dtype=torch.float32),
            prior.chunk_assignment,
            prior.chunk_offsets,
            enable_gqa=True,
        )

        self.assertTrue(torch.allclose(actual, expected, atol=1e-5, rtol=1e-5))

    def test_custom_op_gradients_match_chunk_score_reference(self) -> None:
        torch.manual_seed(10)
        chunk_assignment = torch.arange(8, dtype=torch.long) // 4
        chunk_offsets = (0, 4, 8)

        def make_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            q = torch.randn(2, 4, 8, 4, dtype=torch.float32, requires_grad=True)
            k = torch.randn(2, 4, 8, 4, dtype=torch.float32, requires_grad=True)
            v = torch.randn(2, 4, 8, 4, dtype=torch.float32, requires_grad=True)
            chunk_scores = torch.randn(2, 4, 8, 2, dtype=torch.float32, requires_grad=True)
            return q, k, v, chunk_scores

        q_ref, k_ref, v_ref, chunk_scores_ref = make_inputs()
        q_test = q_ref.detach().clone().requires_grad_(True)
        k_test = k_ref.detach().clone().requires_grad_(True)
        v_test = v_ref.detach().clone().requires_grad_(True)
        chunk_scores_test = chunk_scores_ref.detach().clone().requires_grad_(True)

        ref_loss = lao_attention_from_chunk_scores(
            q_ref,
            k_ref,
            v_ref,
            chunk_scores_ref,
            chunk_assignment,
            chunk_offsets,
        ).square().mean()
        test_loss = lao_attention_exact(
            q_test,
            k_test,
            v_test,
            chunk_scores_test,
            chunk_assignment,
            chunk_offsets,
        ).square().mean()

        ref_grads = torch.autograd.grad(ref_loss, (q_ref, k_ref, v_ref, chunk_scores_ref))
        test_grads = torch.autograd.grad(test_loss, (q_test, k_test, v_test, chunk_scores_test))

        self.assertTrue(torch.allclose(test_loss, ref_loss, atol=1e-6, rtol=1e-6))
        for ref_grad, test_grad in zip(ref_grads, test_grads):
            self.assertTrue(torch.allclose(test_grad, ref_grad, atol=1e-5, rtol=1e-5))

    def test_custom_op_registration_passes_opcheck(self) -> None:
        torch.manual_seed(11)
        q = torch.randn(1, 2, 8, 4, dtype=torch.float64, requires_grad=True)
        k = torch.randn(1, 2, 8, 4, dtype=torch.float64, requires_grad=True)
        v = torch.randn(1, 2, 8, 4, dtype=torch.float64, requires_grad=True)
        chunk_scores = torch.randn(1, 2, 8, 2, dtype=torch.float64, requires_grad=True)
        chunk_assignment = torch.arange(8, dtype=torch.long) // 4

        torch.library.opcheck(
            lao_attention_exact,
            (q, k, v, chunk_scores, chunk_assignment, (0, 4, 8), False),
        )

    def test_lao_attention_dispatches_to_custom_op_when_requested(self) -> None:
        torch.manual_seed(12)
        lao = LAO(model_dim=16, config=LAOConfig(chunk_size=4, d_kq=4, d_lao=8, smoothing_steps=1, num_heads=4))
        x = torch.randn(2, 8, 16)
        q = torch.randn(2, 4, 8, 4)
        k = torch.randn(2, 2, 8, 4)
        v = torch.randn(2, 2, 8, 4)
        prior = lao(x)

        self.assertFalse(lao_custom_op_requested())
        with mock.patch.dict("os.environ", {"LAO_USE_CUSTOM_OP": "1"}, clear=False):
            actual = lao_attention(q, k, v, prior, enable_gqa=True)
        expected = lao_attention_exact(
            q,
            k,
            v,
            lao_chunk_scores(prior, dtype=torch.float32),
            prior.chunk_assignment,
            prior.chunk_offsets,
            enable_gqa=True,
        )

        self.assertTrue(torch.allclose(actual, expected, atol=1e-5, rtol=1e-5))

    def test_custom_op_runs_under_torch_compile(self) -> None:
        torch.manual_seed(13)
        q = torch.randn(1, 2, 8, 4, dtype=torch.float32)
        k = torch.randn(1, 2, 8, 4, dtype=torch.float32)
        v = torch.randn(1, 2, 8, 4, dtype=torch.float32)
        chunk_scores = torch.randn(1, 2, 8, 2, dtype=torch.float32)
        chunk_assignment = torch.arange(8, dtype=torch.long) // 4
        chunk_offsets = (0, 4, 8)

        def fn(q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, chunk_scores_in: torch.Tensor) -> torch.Tensor:
            return lao_attention_exact(q_in, k_in, v_in, chunk_scores_in, chunk_assignment, chunk_offsets, False)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        expected = fn(q, k, v, chunk_scores)
        actual = compiled(q, k, v, chunk_scores)

        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-6))


if __name__ == "__main__":
    unittest.main()
