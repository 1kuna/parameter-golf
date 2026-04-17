from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class CompletedChunkModulationConfig:
    chunk_size: int
    pooling_type: str = "mean"
    recurrence_type: str = "gru"

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if self.pooling_type != "mean":
            raise NotImplementedError(f"Unsupported pooling_type: {self.pooling_type}")
        if self.recurrence_type not in {"gru", "input_only"}:
            raise NotImplementedError(f"Unsupported recurrence_type: {self.recurrence_type}")


class CompletedChunkModulation(nn.Module):
    def __init__(self, model_dim: int, config: CompletedChunkModulationConfig):
        super().__init__()
        self.model_dim = model_dim
        self.config = config
        self.update_input_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.candidate_input_proj = nn.Linear(model_dim, model_dim, bias=False)
        if self.config.recurrence_type == "gru":
            self.update_state_proj = nn.Linear(model_dim, model_dim, bias=False)
            self.candidate_state_proj = nn.Linear(model_dim, model_dim, bias=False)
        else:
            self.update_state_proj = None
            self.candidate_state_proj = None
        self.mod_proj = nn.Linear(model_dim, 2 * model_dim, bias=False)
        nn.init.zeros_(self.mod_proj.weight)

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        return {
            "zero_init_modulation_projection": list(self.mod_proj.parameters()),
            "recurrent": list(self.update_input_proj.parameters())
            + list(self.candidate_input_proj.parameters())
            + ([] if self.update_state_proj is None else list(self.update_state_proj.parameters()))
            + ([] if self.candidate_state_proj is None else list(self.candidate_state_proj.parameters())),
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

    def _recurrent_states(self, chunk_summaries: Tensor) -> Tensor:
        batch_size, num_chunks, _ = chunk_summaries.shape
        state = chunk_summaries.new_zeros(batch_size, self.model_dim)
        states: list[Tensor] = []
        for chunk_idx in range(num_chunks):
            chunk = chunk_summaries[:, chunk_idx, :]
            if self.update_state_proj is None or self.candidate_state_proj is None:
                update = torch.sigmoid(self.update_input_proj(chunk))
                candidate = torch.tanh(self.candidate_input_proj(chunk))
            else:
                update = torch.sigmoid(self.update_input_proj(chunk) + self.update_state_proj(state))
                candidate = torch.tanh(self.candidate_input_proj(chunk) + self.candidate_state_proj(state))
            state = update * candidate + (1.0 - update) * state
            states.append(state)
        if not states:
            return chunk_summaries.new_zeros(batch_size, 0, self.model_dim)
        return torch.stack(states, dim=1)

    def forward(self, hidden_states: Tensor) -> tuple[Tensor, Tensor]:
        if hidden_states.ndim != 3:
            raise ValueError(f"hidden_states must have shape (B, T, D), got {tuple(hidden_states.shape)}")
        batch_size, seqlen, _ = hidden_states.shape
        if seqlen == 0:
            return hidden_states, hidden_states
        chunk_assignment = self._chunk_assignment(seqlen, hidden_states.device)
        chunk_summaries = self._pool_chunk_summaries(hidden_states)
        recurrent_states = self._recurrent_states(chunk_summaries)
        prev_chunk_assignment = chunk_assignment - 1
        has_prev_chunk = prev_chunk_assignment >= 0
        gather_index = prev_chunk_assignment.clamp_min(0).view(1, seqlen, 1).expand(batch_size, seqlen, self.model_dim)
        gathered = recurrent_states.gather(dim=1, index=gather_index)
        gathered = torch.where(has_prev_chunk.view(1, seqlen, 1), gathered, torch.zeros_like(gathered))
        modulation = self.mod_proj(gathered)
        scale, shift = modulation.chunk(2, dim=-1)
        return scale, shift
