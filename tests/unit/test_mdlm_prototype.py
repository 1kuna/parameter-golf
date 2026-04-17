from __future__ import annotations

import torch

from src.mdlm.prototype import (
    apply_absorbing_mask,
    log_linear_noise_schedule,
    masked_token_nll,
    sample_antithetic_times,
)


def test_antithetic_time_sampling_stays_in_unit_interval() -> None:
    times = sample_antithetic_times(7)
    assert torch.all(times >= 0.0)
    assert torch.all(times <= 1.0)


def test_log_linear_noise_schedule_is_monotonic() -> None:
    times = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32)
    mask_probs = log_linear_noise_schedule(times)
    assert mask_probs[0] < mask_probs[1] < mask_probs[2]


def test_apply_absorbing_mask_only_replaces_masked_positions() -> None:
    input_ids = torch.tensor([[4, 5, 6]], dtype=torch.long)
    mask = torch.tensor([[False, True, False]])
    masked = apply_absorbing_mask(input_ids, mask, mask_token_id=3)
    assert masked.tolist() == [[4, 3, 6]]


def test_masked_token_nll_zeroes_visible_tokens() -> None:
    logits = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]], dtype=torch.float32)
    targets = torch.tensor([[0, 1]], dtype=torch.long)
    loss_mask = torch.tensor([[True, False]])
    token_nll = masked_token_nll(logits, targets, loss_mask)
    assert token_nll.shape == targets.shape
    assert token_nll[0, 1].item() == 0.0

