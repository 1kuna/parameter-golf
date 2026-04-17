from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class CompletedChunkAttentionMemoryConfig:
    chunk_size: int
    num_heads: int
    head_dim: int
    num_slots: int = 1
    score_alpha: float = 1.0
    pooling_type: str = "mean"

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if self.num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {self.num_heads}")
        if self.head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {self.head_dim}")
        if self.num_slots <= 0:
            raise ValueError(f"num_slots must be positive, got {self.num_slots}")
        if self.score_alpha <= 0.0:
            raise ValueError(f"score_alpha must be positive, got {self.score_alpha}")
        if self.pooling_type != "mean":
            raise NotImplementedError(f"Unsupported pooling_type: {self.pooling_type}")


@dataclass(frozen=True)
class CompletedChunkAttentionMemory:
    k: Tensor  # [B, H, M, D]
    v: Tensor  # [B, H, M, D]
    token_chunk_assignment: Tensor  # [T]
    memory_chunk_assignment: Tensor  # [M]
    score_alpha: float


class CompletedChunkAttentionMemoryModule(nn.Module):
    def __init__(self, model_dim: int, config: CompletedChunkAttentionMemoryConfig):
        super().__init__()
        self.model_dim = model_dim
        self.config = config
        hidden = config.num_heads * config.head_dim
        self.slot_embeddings = nn.Parameter(torch.empty(config.num_slots, model_dim))
        self.k_proj = nn.Linear(model_dim, hidden, bias=False)
        self.v_proj = nn.Linear(model_dim, hidden, bias=False)
        nn.init.normal_(self.slot_embeddings, mean=0.0, std=0.02)

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        return {
            "slot_embeddings": [self.slot_embeddings],
            "key_projection": list(self.k_proj.parameters()),
            "value_projection": list(self.v_proj.parameters()),
        }

    def _chunk_assignment(self, seqlen: int, device: torch.device) -> Tensor:
        return torch.arange(seqlen, device=device, dtype=torch.long) // self.config.chunk_size

    def _pool_chunk_summaries(self, hidden_states: Tensor) -> Tensor:
        batch_size, seqlen, _ = hidden_states.shape
        if seqlen == 0:
            return hidden_states.new_zeros(batch_size, 0, self.model_dim)
        chunk_size = self.config.chunk_size
        num_chunks = (seqlen + chunk_size - 1) // chunk_size
        padded_tokens = num_chunks * chunk_size
        pad = hidden_states.new_zeros(batch_size, padded_tokens - seqlen, self.model_dim)
        padded = torch.cat((hidden_states, pad), dim=1)
        chunked = padded.reshape(batch_size, num_chunks, chunk_size, self.model_dim)
        valid = (torch.arange(padded_tokens, device=hidden_states.device) < seqlen).to(dtype=hidden_states.dtype)
        valid = valid.view(1, num_chunks, chunk_size, 1)
        chunk_sums = (chunked * valid).sum(dim=2)
        chunk_counts = valid.sum(dim=2)
        return chunk_sums / chunk_counts

    def forward(self, hidden_states: Tensor) -> CompletedChunkAttentionMemory:
        if hidden_states.ndim != 3:
            raise ValueError(f"hidden_states must have shape (B, T, D), got {tuple(hidden_states.shape)}")
        batch_size, seqlen, _ = hidden_states.shape
        token_chunk_assignment = self._chunk_assignment(seqlen, hidden_states.device)
        chunk_summaries = self._pool_chunk_summaries(hidden_states)
        num_chunks = chunk_summaries.shape[1]
        slot_inputs = chunk_summaries[:, :, None, :] + self.slot_embeddings[None, None, :, :].to(
            dtype=chunk_summaries.dtype
        )
        slot_inputs = slot_inputs.reshape(batch_size, num_chunks * self.config.num_slots, self.model_dim)
        k = self.k_proj(slot_inputs).reshape(
            batch_size, num_chunks * self.config.num_slots, self.config.num_heads, self.config.head_dim
        )
        v = self.v_proj(slot_inputs).reshape(
            batch_size, num_chunks * self.config.num_slots, self.config.num_heads, self.config.head_dim
        )
        memory_chunk_assignment = torch.arange(num_chunks, device=hidden_states.device, dtype=torch.long)
        memory_chunk_assignment = memory_chunk_assignment.repeat_interleave(self.config.num_slots)
        return CompletedChunkAttentionMemory(
            k=k.transpose(1, 2),
            v=v.transpose(1, 2),
            token_chunk_assignment=token_chunk_assignment,
            memory_chunk_assignment=memory_chunk_assignment,
            score_alpha=self.config.score_alpha,
        )


def completed_chunk_memory_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    memory: CompletedChunkAttentionMemory | None,
    *,
    enable_gqa: bool,
) -> Tensor:
    if memory is None:
        raise ValueError("memory must be provided")
    if enable_gqa and k.shape[1] != q.shape[1]:
        repeat = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    scale = 1.0 / math.sqrt(q.shape[-1])
    token_scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    upper = torch.triu(
        torch.ones((token_scores.shape[-2], token_scores.shape[-1]), device=token_scores.device, dtype=torch.bool),
        diagonal=1,
    )
    token_scores = token_scores.masked_fill(upper, torch.finfo(token_scores.dtype).min)
    memory_scores = torch.matmul(q.float(), memory.k.float().transpose(-2, -1)) * (scale * memory.score_alpha)
    valid_memory = memory.memory_chunk_assignment.view(1, 1, 1, -1) < memory.token_chunk_assignment.view(1, 1, -1, 1)
    memory_scores = memory_scores.masked_fill(~valid_memory, torch.finfo(memory_scores.dtype).min)
    combined_scores = torch.cat((memory_scores, token_scores), dim=-1)
    weights = torch.softmax(combined_scores, dim=-1).to(dtype=q.dtype)
    memory_weights = weights[..., : memory_scores.shape[-1]]
    token_weights = weights[..., memory_scores.shape[-1] :]
    out = torch.matmul(memory_weights, memory.v.to(dtype=q.dtype)) + torch.matmul(token_weights, v)
    return out
