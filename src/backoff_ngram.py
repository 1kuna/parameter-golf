from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class BackoffNgramConfig:
    vocab_size: int
    orders: tuple[int, ...] = (2, 3, 4)
    weights: tuple[float, ...] = (0.20, 0.15, 0.10)

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if not self.orders:
            raise ValueError("orders must be non-empty")
        if len(self.orders) != len(self.weights):
            raise ValueError("orders and weights must have the same length")
        if tuple(sorted(self.orders)) != self.orders:
            raise ValueError(f"orders must be sorted ascending, got {self.orders}")
        if min(self.orders) < 2:
            raise ValueError(f"minimum n-gram order is 2, got {self.orders}")
        for weight in self.weights:
            if not 0.0 <= weight <= 1.0:
                raise ValueError(f"weights must be in [0, 1], got {weight}")


class BackoffHistoryState:
    def __init__(self, config: BackoffNgramConfig):
        self.config = config
        self.max_context = max(config.orders) - 1
        self.recent_tokens: deque[int] = deque(maxlen=self.max_context)
        self.counts_by_order: dict[int, dict[tuple[int, ...], dict[int, int]]] = {
            order: {} for order in config.orders
        }

    def observe(self, token_id: int) -> None:
        token = int(token_id)
        for order in self.config.orders:
            context_len = order - 1
            if len(self.recent_tokens) < context_len:
                continue
            context = tuple(list(self.recent_tokens)[-context_len:])
            order_counts = self.counts_by_order[order].setdefault(context, {})
            order_counts[token] = order_counts.get(token, 0) + 1
        self.recent_tokens.append(token)

    def prime(self, tokens: Sequence[int] | Tensor) -> None:
        if isinstance(tokens, Tensor):
            values = tokens.reshape(-1).tolist()
        else:
            values = list(tokens)
        for token in values:
            self.observe(int(token))

    def context_for_order(self, order: int) -> tuple[int, ...] | None:
        context_len = order - 1
        if len(self.recent_tokens) < context_len:
            return None
        return tuple(list(self.recent_tokens)[-context_len:])


class NgramExpert:
    def __init__(self, order: int, weight: float, vocab_size: int):
        self.order = order
        self.weight = weight
        self.vocab_size = vocab_size

    def mix(self, fallback_probs: Tensor, history_state: BackoffHistoryState) -> Tensor:
        context = history_state.context_for_order(self.order)
        if context is None:
            return fallback_probs
        counts = history_state.counts_by_order[self.order].get(context)
        if not counts:
            return fallback_probs
        mle = torch.zeros_like(fallback_probs, dtype=torch.float32)
        total = 0
        for token_id, count in counts.items():
            mle[token_id] = float(count)
            total += count
        mle /= max(total, 1)
        return self.weight * mle + (1.0 - self.weight) * fallback_probs


class BackoffNgramMixer:
    def __init__(self, config: BackoffNgramConfig):
        self.config = config
        self.experts = [
            NgramExpert(order=order, weight=weight, vocab_size=config.vocab_size)
            for order, weight in zip(config.orders, config.weights)
        ]

    def new_state(self, prime_tokens: Sequence[int] | Tensor | None = None) -> BackoffHistoryState:
        state = BackoffHistoryState(self.config)
        if prime_tokens is not None:
            state.prime(prime_tokens)
        return state

    def __call__(self, neural_log_probs: Tensor, history_state: BackoffHistoryState) -> Tensor:
        fallback = neural_log_probs.to(dtype=torch.float32).log_softmax(dim=-1).exp()
        mixed = fallback
        for expert in self.experts:
            mixed = expert.mix(mixed, history_state)
        mixed = mixed / mixed.sum()
        return mixed.log()

    def score_sequence(
        self,
        neural_logits: Tensor,
        sequence_tokens: Tensor,
        history_state: BackoffHistoryState | None = None,
    ) -> tuple[Tensor, BackoffHistoryState]:
        if sequence_tokens.ndim != 1:
            raise ValueError(f"sequence_tokens must be rank-1, got {sequence_tokens.shape}")
        if neural_logits.ndim != 2:
            raise ValueError(f"neural_logits must be rank-2, got {neural_logits.shape}")
        if sequence_tokens.numel() != neural_logits.shape[0] + 1:
            raise ValueError(
                "sequence length must be exactly one longer than logits length, "
                f"got tokens={sequence_tokens.numel()} logits={neural_logits.shape[0]}"
            )
        state = history_state if history_state is not None else self.new_state()
        token_nlls = []
        for idx in range(neural_logits.shape[0]):
            state.observe(int(sequence_tokens[idx].item()))
            mixed_log_probs = self(F.log_softmax(neural_logits[idx], dim=-1), state)
            token_nlls.append(-mixed_log_probs[int(sequence_tokens[idx + 1].item())])
        return torch.stack(token_nlls), state
