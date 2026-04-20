from __future__ import annotations

import torch

from src.backoff_ngram import BackoffHistoryState, BackoffNgramConfig, BackoffNgramMixer


def test_backoff_config_rejects_invalid_orders() -> None:
    try:
        BackoffNgramConfig(vocab_size=8, orders=(1, 2), weights=(0.2, 0.1))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for order < 2")


def test_mixer_is_identity_when_weights_are_zero() -> None:
    mixer = BackoffNgramMixer(BackoffNgramConfig(vocab_size=4, orders=(2,), weights=(0.0,)))
    state = mixer.new_state(prime_tokens=[1, 2])
    neural_log_probs = torch.log(torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32))
    mixed = mixer(neural_log_probs, state).exp()
    assert torch.allclose(mixed, neural_log_probs.exp(), atol=1e-6)


def test_mixer_output_stays_normalized_across_multiple_orders() -> None:
    mixer = BackoffNgramMixer(
        BackoffNgramConfig(vocab_size=6, orders=(2, 3, 4), weights=(0.20, 0.15, 0.10))
    )
    state = mixer.new_state(prime_tokens=[1, 2, 3, 1, 2, 4])
    neural_log_probs = torch.log(torch.tensor([0.05, 0.10, 0.15, 0.20, 0.20, 0.30], dtype=torch.float32))
    mixed = mixer(neural_log_probs, state).exp()
    assert torch.isclose(mixed.sum(), torch.tensor(1.0), atol=1e-6)
    assert torch.all(mixed >= 0.0)


def test_update_after_prevents_future_leakage() -> None:
    mixer = BackoffNgramMixer(BackoffNgramConfig(vocab_size=5, orders=(2,), weights=(1.0,)))
    state = BackoffHistoryState(mixer.config)
    neural = torch.zeros(5, dtype=torch.float32)

    state.observe(1)
    before = mixer(neural, state).exp()
    assert torch.allclose(before, torch.full((5,), 0.2), atol=1e-6)

    state.observe(2)
    state.observe(1)
    after = mixer(neural, state).exp()
    assert after[2] > before[2]
    assert torch.isclose(after.sum(), torch.tensor(1.0), atol=1e-6)


def test_score_sequence_uses_overlapping_token_as_next_batch_context() -> None:
    mixer = BackoffNgramMixer(BackoffNgramConfig(vocab_size=4, orders=(2,), weights=(1.0,)))
    logits = torch.zeros((3, 4), dtype=torch.float32)
    tokens = torch.tensor([1, 2, 1, 2], dtype=torch.long)
    token_nll, _ = mixer.score_sequence(logits, tokens)
    assert token_nll.shape == (3,)
    assert token_nll[-1] < token_nll[0]


def test_zero_weight_score_sequence_matches_baseline_cross_entropy() -> None:
    mixer = BackoffNgramMixer(BackoffNgramConfig(vocab_size=4, orders=(2, 3), weights=(0.0, 0.0)))
    logits = torch.tensor(
        [
            [2.0, 1.0, 0.0, -1.0],
            [0.5, 1.5, 0.0, -0.5],
            [1.0, 0.0, 2.0, -1.0],
        ],
        dtype=torch.float32,
    )
    tokens = torch.tensor([0, 1, 2, 2], dtype=torch.long)
    token_nll, _ = mixer.score_sequence(logits, tokens)
    expected = -torch.log_softmax(logits, dim=-1).gather(dim=-1, index=tokens[1:].unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(token_nll, expected, atol=1e-6)
