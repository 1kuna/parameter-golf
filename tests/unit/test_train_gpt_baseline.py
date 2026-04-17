from __future__ import annotations

import torch
import torch.nn.functional as F

from train_gpt import GPT


def test_forward_logits_matches_forward_cross_entropy() -> None:
    model = GPT(
        vocab_size=32,
        num_layers=2,
        model_dim=32,
        num_heads=4,
        num_kv_heads=2,
        mlp_mult=2,
        tie_embeddings=True,
        tied_embed_init_std=0.01,
        logit_softcap=30.0,
        rope_base=10000.0,
        qk_gain_init=1.5,
    )
    x = torch.randint(0, 32, (2, 8))
    y = torch.randint(0, 32, (2, 8))
    logits = model.forward_logits(x)
    expected = F.cross_entropy(logits.reshape(-1, 32).float(), y.reshape(-1), reduction="mean")
    actual = model(x, y)
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-5)
