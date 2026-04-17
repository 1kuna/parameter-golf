from __future__ import annotations

import math

import torch

from src.mdlm import DEFAULT_MDLMTOKENIZER_SPEC
from src.mdlm.scoring import val_var_bpb_from_token_nll
from src.scoring import SentencePieceByteLUT, count_sentencepiece_token_bytes


def test_sentencepiece_byte_count_respects_leading_space_and_boundary_tokens() -> None:
    luts = SentencePieceByteLUT(
        base_bytes=torch.tensor([0, 1, 2, 1], dtype=torch.int16),
        has_leading_space=torch.tensor([False, False, True, False], dtype=torch.bool),
        is_boundary_token=torch.tensor([True, False, False, False], dtype=torch.bool),
    )
    prev_ids = torch.tensor([0, 1, 2], dtype=torch.long)
    tgt_ids = torch.tensor([2, 2, 3], dtype=torch.long)
    token_bytes = count_sentencepiece_token_bytes(prev_ids, tgt_ids, luts)
    assert token_bytes.tolist() == [2, 3, 1]


def test_val_var_bpb_matches_total_nll_over_total_bytes() -> None:
    luts = SentencePieceByteLUT(
        base_bytes=torch.tensor([0, 1, 2], dtype=torch.int16),
        has_leading_space=torch.tensor([False, False, False], dtype=torch.bool),
        is_boundary_token=torch.tensor([True, False, False], dtype=torch.bool),
    )
    token_nll = torch.tensor([math.log(2.0), math.log(4.0)], dtype=torch.float32)
    prev_ids = torch.tensor([0, 1], dtype=torch.long)
    tgt_ids = torch.tensor([1, 2], dtype=torch.long)
    val_var_bpb = val_var_bpb_from_token_nll(token_nll, prev_ids, tgt_ids, luts)
    expected = 3.0 / 3.0
    assert torch.isclose(val_var_bpb, torch.tensor(expected), atol=1e-6)


def test_mdlm_tokenizer_spec_is_locked() -> None:
    spec = DEFAULT_MDLMTOKENIZER_SPEC
    assert spec.vocab_size == 1024
    assert (spec.bos_token_id, spec.pad_token_id, spec.eos_token_id, spec.mask_token_id) == (0, 1, 2, 3)
    assert spec.learned_bpe_pieces == 1020
