from __future__ import annotations

import math
import os
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from .module import AttentionPrior

try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    _FLEX_ATTENTION_AVAILABLE = True
except ImportError:
    create_block_mask = None
    flex_attention = None
    _FLEX_ATTENTION_AVAILABLE = False

_BLOCK_MASK_CACHE: dict[tuple[str, int | None, int, int], object] = {}


def _apply_lao_softcap(scores: Tensor, bias_softcap: float) -> Tensor:
    if bias_softcap <= 0:
        return scores
    softcap = scores.new_tensor(bias_softcap)
    return softcap * torch.tanh(scores / softcap)


def lao_chunk_scores(prior: AttentionPrior, dtype: torch.dtype | None = None) -> Tensor:
    q_lao = prior.q_lao if dtype is None else prior.q_lao.to(dtype=dtype)
    k_lao = prior.k_lao if dtype is None else prior.k_lao.to(dtype=dtype)
    if q_lao.shape[2] != k_lao.shape[2]:
        raise ValueError("LAO prior head count must match")
    scores = torch.einsum("bthd,bkhd->bhtk", q_lao, k_lao) * prior.score_scale
    return _apply_lao_softcap(scores, prior.bias_softcap)


def materialize_lao_bias(prior: AttentionPrior, dtype: torch.dtype | None = None) -> Tensor:
    q_lao = prior.q_lao if dtype is None else prior.q_lao.to(dtype=dtype)
    chunk_assignment = prior.chunk_assignment.to(device=q_lao.device, dtype=torch.long)
    scores = lao_chunk_scores(prior, dtype=dtype)
    return materialize_lao_bias_from_chunk_scores(scores, chunk_assignment)


def materialize_lao_bias_from_chunk_scores(chunk_scores: Tensor, chunk_assignment: Tensor) -> Tensor:
    chunk_assignment = chunk_assignment.to(device=chunk_scores.device, dtype=torch.long)
    by_position = chunk_scores.index_select(-1, chunk_assignment)
    query_chunk = chunk_assignment.view(1, 1, -1, 1)
    key_chunk = chunk_assignment.view(1, 1, 1, -1)
    return by_position.masked_fill(key_chunk >= query_chunk, 0.0)


def lao_flex_attention_requested() -> bool:
    return os.environ.get("LAO_USE_FLEX_ATTENTION", "0") != "0"


def _custom_op_attention_requested() -> bool:
    return os.environ.get("LAO_USE_CUSTOM_OP", "0") != "0"


def _is_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and hasattr(compiler, "is_compiling"):
        return bool(compiler.is_compiling())
    dynamo = getattr(torch, "_dynamo", None)
    if dynamo is not None and hasattr(dynamo, "is_compiling"):
        return bool(dynamo.is_compiling())
    return False


def _causal_mask_mod(batch: Tensor, head: Tensor, q_idx: Tensor, kv_idx: Tensor) -> Tensor:
    del batch, head
    return kv_idx <= q_idx


def prime_lao_flex_attention_cache(device: torch.device, q_len: int, kv_len: int | None = None) -> None:
    if create_block_mask is None:
        return
    actual_kv_len = q_len if kv_len is None else kv_len
    key = (device.type, device.index, q_len, actual_kv_len)
    if key not in _BLOCK_MASK_CACHE:
        _BLOCK_MASK_CACHE[key] = create_block_mask(
            _causal_mask_mod,
            B=None,
            H=None,
            Q_LEN=q_len,
            KV_LEN=actual_kv_len,
            device=device,
            _compile=True,
        )


def _get_causal_block_mask(q: Tensor, k: Tensor):
    key = (q.device.type, q.device.index, q.shape[-2], k.shape[-2])
    block_mask = _BLOCK_MASK_CACHE.get(key)
    if block_mask is not None:
        return block_mask
    if _is_compiling():
        raise RuntimeError(f"Missing flex attention block mask cache for key={key}")
    prime_lao_flex_attention_cache(q.device, q.shape[-2], k.shape[-2])
    block_mask = _BLOCK_MASK_CACHE.get(key)
    if block_mask is None:
        raise RuntimeError(f"Failed to create flex attention block mask for key={key}")
    return block_mask


def _should_use_flex_attention(q: Tensor, prior: AttentionPrior | None) -> bool:
    return (
        prior is not None
        and _FLEX_ATTENTION_AVAILABLE
        and q.is_cuda
        and lao_flex_attention_requested()
        and _is_compiling()
    )


def _should_use_custom_op(prior: AttentionPrior | None) -> bool:
    return prior is not None and _custom_op_attention_requested()


def _custom_op_lao_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    prior: AttentionPrior,
    *,
    enable_gqa: bool,
) -> Tensor:
    from .custom_op import lao_attention_exact

    return lao_attention_exact(
        q,
        k,
        v,
        lao_chunk_scores(prior, dtype=torch.float32),
        prior.chunk_assignment,
        prior.chunk_offsets,
        enable_gqa=enable_gqa,
    )


def _flex_lao_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    prior: AttentionPrior,
    *,
    enable_gqa: bool,
) -> Tensor:
    if flex_attention is None:
        raise RuntimeError("flex attention requested but unavailable")
    q_lao = prior.q_lao.to(dtype=q.dtype)
    k_lao = prior.k_lao.to(dtype=q.dtype)
    chunk_assignment = prior.chunk_assignment.to(device=q.device, dtype=torch.long)
    lao_scale = q.new_tensor(prior.score_scale)
    chunk_scores = torch.einsum("bthd,bkhd->bhtk", q_lao, k_lao) * lao_scale
    chunk_scores = _apply_lao_softcap(chunk_scores, prior.bias_softcap)
    block_mask = _get_causal_block_mask(q, k)

    def score_mod(score: Tensor, batch: Tensor, head: Tensor, q_idx: Tensor, kv_idx: Tensor) -> Tensor:
        q_chunk = chunk_assignment[q_idx]
        kv_chunk = chunk_assignment[kv_idx]
        lao_score = chunk_scores[batch, head, q_idx, kv_chunk]
        return torch.where(kv_chunk < q_chunk, score + lao_score, score)

    return flex_attention(
        q,
        k,
        v,
        score_mod=score_mod,
        block_mask=block_mask,
        scale=1.0 / math.sqrt(q.shape[-1]),
        enable_gqa=enable_gqa,
    )


def _causal_mask_tensor(attn: Tensor) -> Tensor:
    upper = torch.triu(
        torch.ones((attn.shape[-2], attn.shape[-1]), device=attn.device, dtype=torch.bool),
        diagonal=1,
    )
    return attn.masked_fill(upper, torch.finfo(attn.dtype).min)


def lao_attention_explicit_from_chunk_scores(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    chunk_scores: Tensor,
    chunk_assignment: Tensor,
    *,
    enable_gqa: bool = False,
) -> Tensor:
    if enable_gqa and k.shape[1] != q.shape[1]:
        repeat = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(q.shape[-1])
    scores = scores + materialize_lao_bias_from_chunk_scores(chunk_scores.to(device=q.device, dtype=scores.dtype), chunk_assignment)
    scores = _causal_mask_tensor(scores)
    weights = torch.softmax(scores, dim=-1).to(dtype=q.dtype)
    return torch.matmul(weights, v)


def lao_attention_chunk_oracle(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    prior: AttentionPrior,
    *,
    enable_gqa: bool = False,
) -> Tensor:
    return lao_attention_from_chunk_scores(
        q,
        k,
        v,
        lao_chunk_scores(prior, dtype=torch.float32),
        prior.chunk_assignment,
        prior.chunk_offsets,
        enable_gqa=enable_gqa,
    )


def lao_attention_from_chunk_scores(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    chunk_scores: Tensor,
    chunk_assignment: Tensor,
    chunk_offsets: Sequence[int],
    *,
    enable_gqa: bool = False,
) -> Tensor:
    if enable_gqa and k.shape[1] != q.shape[1]:
        repeat = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    _, _, seqlen, head_dim = q.shape
    if chunk_scores.ndim != 4:
        raise ValueError(f"chunk_scores must have shape (B, H, T, C), got {tuple(chunk_scores.shape)}")
    if chunk_assignment.ndim != 1:
        raise ValueError(f"chunk_assignment must have shape (T,), got {tuple(chunk_assignment.shape)}")
    if chunk_scores.shape[0] != q.shape[0]:
        raise ValueError("chunk_scores batch size must match q")
    if chunk_scores.shape[1] != q.shape[1]:
        raise ValueError("chunk_scores head count must match q")
    if chunk_scores.shape[2] != seqlen:
        raise ValueError("chunk_scores sequence length must match q")
    chunk_assignment = chunk_assignment.to(device=q.device, dtype=torch.long)
    if chunk_assignment.numel() != seqlen:
        raise ValueError("chunk_assignment length must match q sequence length")
    chunk_offsets = tuple(int(offset) for offset in chunk_offsets)
    num_chunks = len(chunk_offsets) - 1
    if num_chunks <= 0:
        raise ValueError("chunk_offsets must contain at least one chunk")
    if chunk_scores.shape[-1] != num_chunks:
        raise ValueError("chunk_scores chunk count must match chunk_offsets")
    if chunk_offsets[0] != 0 or chunk_offsets[-1] != seqlen:
        raise ValueError("chunk_offsets must span the full sequence")
    if any(stop <= start for start, stop in zip(chunk_offsets, chunk_offsets[1:])):
        raise ValueError("chunk_offsets must be strictly increasing")
    chunk_scores = chunk_scores.to(device=q.device, dtype=torch.float32)
    scale = 1.0 / math.sqrt(head_dim)
    positions = torch.arange(seqlen, device=q.device, dtype=torch.long)
    query_positions = positions.view(1, 1, -1, 1)
    q_float = q.float()
    v_float = v.float()
    query_chunk = chunk_assignment.view(1, 1, -1)
    running_max = torch.full((q.shape[0], q.shape[1], seqlen), torch.finfo(torch.float32).min, device=q.device)
    running_denom = torch.zeros_like(running_max)
    running_num = torch.zeros((*running_max.shape, v.shape[-1]), device=q.device, dtype=torch.float32)
    # Exact online softmax over completed-key chunks; this mirrors the kernel shape we want later.
    for chunk_idx, (start, stop) in enumerate(zip(chunk_offsets, chunk_offsets[1:])):
        chunk_bias = torch.where(
            chunk_idx < query_chunk,
            chunk_scores[:, :, :, chunk_idx],
            torch.zeros_like(running_max),
        )
        local_positions = positions[start:stop].view(1, 1, 1, -1)
        valid = local_positions <= query_positions
        k_chunk = k[:, :, start:stop, :].float()
        v_chunk = v_float[:, :, start:stop, :]
        local_scores = torch.matmul(q_float, k_chunk.transpose(-2, -1)) * scale
        local_scores = local_scores.masked_fill(~valid, torch.finfo(local_scores.dtype).min) + chunk_bias.unsqueeze(-1)
        local_max = local_scores.amax(dim=-1)
        new_max = torch.maximum(running_max, local_max)
        prev_scale = torch.exp(running_max - new_max)
        local_probs = torch.exp(local_scores - new_max.unsqueeze(-1))
        running_num = running_num * prev_scale.unsqueeze(-1) + torch.matmul(local_probs, v_chunk)
        running_denom = running_denom * prev_scale + local_probs.sum(dim=-1)
        running_max = new_max
    return (running_num / running_denom.unsqueeze(-1)).to(dtype=q.dtype)


def lao_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    prior: AttentionPrior | None,
    *,
    enable_gqa: bool = False,
) -> Tensor:
    if prior is None:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True, enable_gqa=enable_gqa)
    if q.shape[0] != prior.q_lao.shape[0]:
        raise ValueError("LAO prior batch size must match q")
    if q.shape[1] != prior.q_lao.shape[2]:
        raise ValueError("LAO prior head count must match q")
    if q.shape[2] != prior.q_lao.shape[1]:
        raise ValueError("LAO prior sequence length must match q")
    if _should_use_flex_attention(q, prior):
        return _flex_lao_attention(q, k, v, prior, enable_gqa=enable_gqa)
    if _should_use_custom_op(prior):
        return _custom_op_lao_attention(q, k, v, prior, enable_gqa=enable_gqa)
    if enable_gqa and k.shape[1] != q.shape[1]:
        repeat = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(q.shape[-1])
    scores = scores + materialize_lao_bias(prior, dtype=scores.dtype)
    scores = _causal_mask_tensor(scores)
    weights = torch.softmax(scores, dim=-1).to(dtype=q.dtype)
    return torch.matmul(weights, v)
