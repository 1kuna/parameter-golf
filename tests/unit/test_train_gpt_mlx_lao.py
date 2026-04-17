from __future__ import annotations

import unittest

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from src.lao import LAOConfig
from train_gpt_mlx import GPT


def _copy_shared_state(src: GPT, dst: GPT) -> None:
    src_state = dict(tree_flatten(src.state))
    dst_state = dict(tree_flatten(dst.state))
    for name, value in src_state.items():
        if name in dst_state:
            dst_state[name] = value
    dst.update(tree_unflatten(list(dst_state.items())))


class MLXLAOTests(unittest.TestCase):
    def _build_models(self) -> tuple[GPT, GPT]:
        mx.random.seed(7)
        vanilla = GPT(
            vocab_size=32,
            num_layers=4,
            dim=16,
            num_heads=4,
            num_kv_heads=2,
            mlp_mult=2,
            logit_chunk_tokens=0,
            logit_softcap=30.0,
            rope_base=10_000.0,
            tied_embed_init_std=0.02,
            qk_gain_init=1.0,
            lao_config=None,
        )
        lao = GPT(
            vocab_size=32,
            num_layers=4,
            dim=16,
            num_heads=4,
            num_kv_heads=2,
            mlp_mult=2,
            logit_chunk_tokens=0,
            logit_softcap=30.0,
            rope_base=10_000.0,
            tied_embed_init_std=0.02,
            qk_gain_init=1.0,
            lao_config=LAOConfig(chunk_size=4, d_kq=4, d_lao=8, smoothing_steps=1, num_heads=4),
        )
        _copy_shared_state(vanilla, lao)
        return vanilla, lao

    def test_zero_init_lao_matches_vanilla(self) -> None:
        vanilla, lao = self._build_models()
        x = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32)
        vanilla_out = vanilla(x)
        lao_out = lao(x)
        mx.eval(vanilla_out, lao_out)
        self.assertLess(float(mx.max(mx.abs(vanilla_out - lao_out)).item()), 1e-5)

    def test_lao_loss_is_finite_and_norm_starts_at_zero(self) -> None:
        _, lao = self._build_models()
        x = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32)
        y = mx.array([[2, 3, 4, 5, 6, 7, 8, 9]], dtype=mx.int32)
        loss = lao.loss(x, y)
        mx.eval(loss)
        self.assertTrue(float(loss.item()) > 0.0)
        self.assertEqual(lao.lao.k_proj_norm(), 0.0)


if __name__ == "__main__":
    unittest.main()
