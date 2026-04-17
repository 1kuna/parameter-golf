from __future__ import annotations

import unittest

import torch

from src.lao import LAO, LAOConfig, materialize_lao_bias


class LAOCausalityTests(unittest.TestCase):
    def test_prefix_bias_is_invariant_to_suffix_noise(self) -> None:
        torch.manual_seed(2)
        lao = LAO(model_dim=8, config=LAOConfig(chunk_size=4, d_kq=4, d_lao=6, smoothing_steps=1, num_heads=2))
        x = torch.randn(1, 16, 8)
        positions = [0, 2, 3, 4, 5, 7, 8, 10, 12]

        for pos in positions:
            x_prime = x.clone()
            if pos + 1 < x.shape[1]:
                x_prime[:, pos + 1 :] = torch.randn_like(x_prime[:, pos + 1 :])
            bias = materialize_lao_bias(lao(x))[0]
            bias_prime = materialize_lao_bias(lao(x_prime))[0]
            self.assertTrue(
                torch.allclose(bias[:, pos, : pos + 1], bias_prime[:, pos, : pos + 1], atol=1e-6, rtol=0.0),
                msg=f"prefix bias changed at query position {pos}",
            )


if __name__ == "__main__":
    unittest.main()
