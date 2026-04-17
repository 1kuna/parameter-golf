from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class CompletedChunkMemoryConfig:
    chunk_size: int
    d_mem: int
    num_heads: int
    num_slots: int = 1
    pooling_type: str = "mean"

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if self.d_mem <= 0:
            raise ValueError(f"d_mem must be positive, got {self.d_mem}")
        if self.num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {self.num_heads}")
        if self.num_slots <= 0:
            raise ValueError(f"num_slots must be positive, got {self.num_slots}")
        if self.pooling_type not in {"mean", "slot_attn"}:
            raise NotImplementedError(f"Unsupported pooling_type: {self.pooling_type}")


class CompletedChunkMemory(nn.Module):
    def __init__(self, model_dim: int, config: CompletedChunkMemoryConfig):
        super().__init__()
        self.model_dim = model_dim
        self.config = config
        hidden = config.num_heads * config.d_mem
        self.q_proj = nn.Linear(model_dim, hidden, bias=False)
        self.slot_embeddings = nn.Parameter(torch.empty(config.num_slots, model_dim))
        self.k_proj = nn.Linear(model_dim, hidden, bias=False)
        self.v_proj = nn.Linear(model_dim, hidden, bias=False)
        self.out_proj = nn.Linear(hidden, model_dim, bias=False)
        nn.init.normal_(self.slot_embeddings, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_proj.weight)

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        return {
            "zero_init_output_projection": list(self.out_proj.parameters()),
            "query_projection": list(self.q_proj.parameters()),
            "slot_embeddings": [self.slot_embeddings],
            "key_projection": list(self.k_proj.parameters()),
            "value_projection": list(self.v_proj.parameters()),
        }

    def _chunk_assignment(self, seqlen: int, device: torch.device) -> Tensor:
        return torch.arange(seqlen, device=device, dtype=torch.long) // self.config.chunk_size

    def _chunked_hidden_states(self, hidden_states: Tensor) -> tuple[Tensor, Tensor]:
        batch_size, seqlen, _ = hidden_states.shape
        if seqlen == 0:
            empty_tokens = hidden_states.new_zeros(batch_size, 0, self.config.chunk_size, self.model_dim)
            empty_valid = hidden_states.new_zeros(1, 0, self.config.chunk_size, 1)
            return empty_tokens, empty_valid
        chunk_size = self.config.chunk_size
        num_chunks = (seqlen + chunk_size - 1) // chunk_size
        padded_tokens = num_chunks * chunk_size
        pad = hidden_states.new_zeros(batch_size, padded_tokens - seqlen, self.model_dim)
        padded = torch.cat((hidden_states, pad), dim=1)
        chunked = padded.reshape(batch_size, num_chunks, chunk_size, self.model_dim)
        valid = (torch.arange(padded_tokens, device=hidden_states.device) < seqlen).to(dtype=hidden_states.dtype)
        valid = valid.view(1, num_chunks, chunk_size, 1)
        return chunked, valid

    def _pool_chunk_summaries(self, hidden_states: Tensor) -> Tensor:
        chunked, valid = self._chunked_hidden_states(hidden_states)
        chunk_sums = (chunked * valid).sum(dim=2)
        chunk_counts = valid.sum(dim=2)
        return chunk_sums / chunk_counts

    def forward(self, hidden_states: Tensor) -> Tensor:
        if hidden_states.ndim != 3:
            raise ValueError(f"hidden_states must have shape (B, T, D), got {tuple(hidden_states.shape)}")
        batch_size, seqlen, _ = hidden_states.shape
        if seqlen == 0:
            return hidden_states
        num_heads = self.config.num_heads
        d_mem = self.config.d_mem
        num_slots = self.config.num_slots
        chunk_assignment = self._chunk_assignment(seqlen, hidden_states.device)
        chunked, valid_chunk_tokens = self._chunked_hidden_states(hidden_states)
        chunk_summaries = self._pool_chunk_summaries(hidden_states)
        query_chunk = chunk_assignment.view(1, 1, seqlen, 1)
        memory_chunk = torch.arange(chunk_summaries.shape[1], device=hidden_states.device, dtype=torch.long)
        memory_chunk = memory_chunk.repeat_interleave(num_slots).view(1, 1, 1, -1)
        valid = memory_chunk < query_chunk

        q = self.q_proj(hidden_states).reshape(batch_size, seqlen, num_heads, d_mem)
        if self.config.pooling_type == "mean":
            slot_inputs = chunk_summaries[:, :, None, :] + self.slot_embeddings[None, None, :, :].to(
                dtype=chunk_summaries.dtype
            )
        else:
            slot_queries = self.slot_embeddings.to(dtype=hidden_states.dtype)
            slot_scores = torch.einsum("sd,bctd->bcst", slot_queries.float(), chunked.float()) / math.sqrt(
                self.model_dim
            )
            slot_scores = slot_scores.masked_fill(~valid_chunk_tokens.squeeze(-1).bool().unsqueeze(2), torch.finfo(slot_scores.dtype).min)
            slot_weights = torch.softmax(slot_scores, dim=-1)
            slot_inputs = torch.einsum("bcst,bctd->bcsd", slot_weights, chunked.float()).to(dtype=hidden_states.dtype)
        slot_inputs = slot_inputs.reshape(batch_size, chunk_summaries.shape[1] * num_slots, self.model_dim)
        k = self.k_proj(slot_inputs).reshape(batch_size, chunk_summaries.shape[1] * num_slots, num_heads, d_mem)
        v = self.v_proj(slot_inputs).reshape(batch_size, chunk_summaries.shape[1] * num_slots, num_heads, d_mem)

        scores = torch.einsum("bthd,bchd->bhtc", q.float(), k.float()) / math.sqrt(d_mem)
        masked_scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        weights = torch.softmax(masked_scores, dim=-1)
        has_memory = valid.any(dim=-1, keepdim=True)
        weights = torch.where(has_memory, weights, torch.zeros_like(weights))
        memory = torch.einsum("bhtc,bchd->bthd", weights, v.float()).reshape(batch_size, seqlen, num_heads * d_mem)
        return self.out_proj(memory.to(dtype=hidden_states.dtype))
