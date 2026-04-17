from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import LAOConfig


def lao_score_scale(config: LAOConfig) -> float:
    return config.score_alpha / (config.d_lao ** 0.5)


@dataclass(frozen=True)
class AttentionPrior:
    q_lao: Tensor
    k_lao: Tensor
    chunk_assignment: Tensor
    chunk_offsets: tuple[int, ...]
    score_scale: float = 1.0
    bias_softcap: float = 0.0

    def __post_init__(self) -> None:
        if self.q_lao.ndim != 4:
            raise ValueError(f"q_lao must have shape (B, T, H, d_kq), got {tuple(self.q_lao.shape)}")
        if self.k_lao.ndim != 4:
            raise ValueError(f"k_lao must have shape (B, K, H, d_kq), got {tuple(self.k_lao.shape)}")
        if self.chunk_assignment.ndim != 1:
            raise ValueError(f"chunk_assignment must have shape (T,), got {tuple(self.chunk_assignment.shape)}")
        if self.q_lao.shape[0] != self.k_lao.shape[0]:
            raise ValueError("q_lao and k_lao batch sizes must match")
        if self.q_lao.shape[2] != self.k_lao.shape[2]:
            raise ValueError("q_lao and k_lao head counts must match")
        if self.q_lao.shape[3] != self.k_lao.shape[3]:
            raise ValueError("q_lao and k_lao feature dims must match")
        if self.q_lao.shape[1] != self.chunk_assignment.numel():
            raise ValueError("chunk_assignment length must match q_lao sequence length")
        if len(self.chunk_offsets) != self.k_lao.shape[1] + 1:
            raise ValueError("chunk_offsets length must be num_chunks + 1")
        if self.chunk_offsets[0] != 0:
            raise ValueError("chunk_offsets must start at 0")
        if self.chunk_offsets[-1] != self.q_lao.shape[1]:
            raise ValueError("chunk_offsets must end at sequence length")
        if any(stop <= start for start, stop in zip(self.chunk_offsets, self.chunk_offsets[1:])):
            raise ValueError("chunk_offsets must be strictly increasing")
        if self.score_scale <= 0:
            raise ValueError("score_scale must be positive")
        if self.bias_softcap < 0:
            raise ValueError("bias_softcap must be non-negative")


class LAO(nn.Module):
    def __init__(self, model_dim: int, config: LAOConfig):
        super().__init__()
        self.model_dim = model_dim
        self.config = config
        self.summary_proj = nn.Linear(model_dim, config.d_lao, bias=False)
        self.q_proj = nn.Linear(model_dim, config.num_heads * config.d_kq, bias=False)
        self.k_proj = nn.Linear(config.d_lao, config.num_heads * config.d_kq, bias=False)
        nn.init.zeros_(self.k_proj.weight)

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        return {
            "zero_init_projection": list(self.k_proj.parameters()),
            "query_projection": list(self.q_proj.parameters()),
            "pooling": list(self.summary_proj.parameters()),
            "smoothing": [],
        }

    def _chunk_assignment(self, seqlen: int, device: torch.device) -> Tensor:
        return torch.arange(seqlen, device=device, dtype=torch.long) // self.config.chunk_size

    def _chunk_offsets(self, seqlen: int) -> tuple[int, ...]:
        offsets = tuple(range(0, seqlen, self.config.chunk_size))
        return offsets + (seqlen,)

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

    def _smooth_keys(self, keys: Tensor) -> Tensor:
        if self.config.smoothing_steps <= 0:
            return keys
        smoothed = keys
        for _ in range(self.config.smoothing_steps):
            prev = torch.cat((torch.zeros_like(smoothed[:, :1]), smoothed[:, :-1]), dim=1)
            smoothed = 0.5 * smoothed + 0.5 * prev
        return smoothed

    def forward(self, hidden_states: Tensor) -> AttentionPrior:
        if hidden_states.ndim != 3:
            raise ValueError(f"hidden_states must have shape (B, T, D), got {tuple(hidden_states.shape)}")
        batch_size, seqlen, _ = hidden_states.shape
        chunk_assignment = self._chunk_assignment(seqlen, hidden_states.device)
        chunk_offsets = self._chunk_offsets(seqlen)
        chunk_summaries = self._pool_chunk_summaries(hidden_states)
        chunk_latents = self.summary_proj(chunk_summaries)

        q_lao = self.q_proj(hidden_states).reshape(
            batch_size,
            seqlen,
            self.config.num_heads,
            self.config.d_kq,
        )
        k_lao = self.k_proj(chunk_latents).reshape(
            batch_size,
            chunk_latents.shape[1],
            self.config.num_heads,
            self.config.d_kq,
        )
        k_lao = self._smooth_keys(k_lao)
        return AttentionPrior(
            q_lao=q_lao,
            k_lao=k_lao,
            chunk_assignment=chunk_assignment,
            chunk_offsets=chunk_offsets,
            score_scale=lao_score_scale(self.config),
            bias_softcap=self.config.bias_softcap,
        )
