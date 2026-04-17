from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import sentencepiece as spm
import torch
from torch import Tensor


@dataclass(frozen=True)
class SentencePieceByteLUT:
    base_bytes: Tensor
    has_leading_space: Tensor
    is_boundary_token: Tensor


def build_sentencepiece_luts(
    sp: spm.SentencePieceProcessor, vocab_size: int, device: torch.device
) -> SentencePieceByteLUT:
    sp_vocab_size = int(sp.vocab_size())
    table_size = max(sp_vocab_size, vocab_size)
    base_bytes_np = np.zeros((table_size,), dtype=np.int16)
    has_leading_space_np = np.zeros((table_size,), dtype=np.bool_)
    is_boundary_token_np = np.ones((table_size,), dtype=np.bool_)
    for token_id in range(sp_vocab_size):
        if sp.is_control(token_id) or sp.is_unknown(token_id) or sp.is_unused(token_id):
            continue
        is_boundary_token_np[token_id] = False
        if sp.is_byte(token_id):
            base_bytes_np[token_id] = 1
            continue
        piece = sp.id_to_piece(token_id)
        if piece.startswith("▁"):
            has_leading_space_np[token_id] = True
            piece = piece[1:]
        base_bytes_np[token_id] = len(piece.encode("utf-8"))
    return SentencePieceByteLUT(
        base_bytes=torch.tensor(base_bytes_np, dtype=torch.int16, device=device),
        has_leading_space=torch.tensor(has_leading_space_np, dtype=torch.bool, device=device),
        is_boundary_token=torch.tensor(is_boundary_token_np, dtype=torch.bool, device=device),
    )


def count_sentencepiece_token_bytes(prev_ids: Tensor, tgt_ids: Tensor, luts: SentencePieceByteLUT) -> Tensor:
    if prev_ids.shape != tgt_ids.shape:
        raise ValueError(f"prev_ids and tgt_ids must match, got {prev_ids.shape} vs {tgt_ids.shape}")
    token_bytes = luts.base_bytes[tgt_ids].to(dtype=torch.int16)
    token_bytes += (luts.has_leading_space[tgt_ids] & ~luts.is_boundary_token[prev_ids]).to(dtype=torch.int16)
    return token_bytes


def sum_sentencepiece_token_bytes(prev_ids: Tensor, tgt_ids: Tensor, luts: SentencePieceByteLUT) -> Tensor:
    return count_sentencepiece_token_bytes(prev_ids, tgt_ids, luts).to(dtype=torch.int64).sum()


def bits_per_byte_from_totals(total_nll_nats: Tensor | float, total_bytes: Tensor | float) -> Tensor | float:
    if isinstance(total_bytes, Tensor):
        if torch.any(total_bytes <= 0):
            raise ValueError("total_bytes must be positive")
    elif total_bytes <= 0:
        raise ValueError("total_bytes must be positive")
    return total_nll_nats / (math.log(2.0) * total_bytes)

