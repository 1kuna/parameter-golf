from __future__ import annotations

import json

import torch

from src.lao import LAO, LAOConfig, lao_attention, lao_attention_exact_cpp, lao_chunk_scores


def main() -> None:
    torch.manual_seed(21)
    lao = LAO(model_dim=16, config=LAOConfig(chunk_size=4, d_kq=4, d_lao=8, smoothing_steps=1, num_heads=4))
    x = torch.randn(2, 8, 16)
    q = torch.randn(2, 4, 8, 4)
    k = torch.randn(2, 2, 8, 4)
    v = torch.randn(2, 2, 8, 4)
    prior = lao(x)

    expected = lao_attention(q, k, v, prior, enable_gqa=True)
    actual = lao_attention_exact_cpp(
        q,
        k,
        v,
        lao_chunk_scores(prior, dtype=torch.float32),
        prior.chunk_assignment,
        prior.chunk_offsets,
        enable_gqa=True,
    )
    print(
        json.dumps(
            {
                "forward_max_abs": float((actual - expected).abs().max().item()),
                "output_shape": list(actual.shape),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
