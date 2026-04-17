from __future__ import annotations

from torch import Tensor

from src.scoring import SentencePieceByteLUT, bits_per_byte_from_totals, sum_sentencepiece_token_bytes


def val_var_bpb_from_totals(total_nll_nats: Tensor | float, total_bytes: Tensor | float) -> Tensor | float:
    return bits_per_byte_from_totals(total_nll_nats, total_bytes)


def val_var_bpb_from_token_nll(
    token_nll_nats: Tensor,
    prev_ids: Tensor,
    tgt_ids: Tensor,
    luts: SentencePieceByteLUT,
) -> Tensor:
    total_bytes = sum_sentencepiece_token_bytes(prev_ids, tgt_ids, luts).to(dtype=token_nll_nats.dtype)
    total_nll = token_nll_nats.sum()
    return val_var_bpb_from_totals(total_nll, total_bytes)
