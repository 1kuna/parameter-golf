from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .config import DEFAULT_MDLMTOKENIZER_SPEC


@dataclass(frozen=True)
class MDLMPrototypeConfig:
    mask_token_id: int = DEFAULT_MDLMTOKENIZER_SPEC.mask_token_id
    schedule_floor: float = 1e-3


def sample_antithetic_times(batch_size: int, device: torch.device | None = None) -> Tensor:
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    half = (batch_size + 1) // 2
    base = torch.rand((half,), device=device, dtype=torch.float32)
    paired = torch.cat([base, 1.0 - base], dim=0)
    return paired[:batch_size]


def log_linear_noise_schedule(times: Tensor, floor: float = 1e-3) -> Tensor:
    if floor <= 0.0 or floor >= 1.0:
        raise ValueError(f"floor must be in (0, 1), got {floor}")
    clamped = times.clamp_(0.0, 1.0)
    return torch.exp(math.log(floor) * (1.0 - clamped))


def apply_absorbing_mask(input_ids: Tensor, mask: Tensor, mask_token_id: int) -> Tensor:
    if input_ids.shape != mask.shape:
        raise ValueError(f"input_ids and mask must match, got {input_ids.shape} vs {mask.shape}")
    return torch.where(mask, torch.full_like(input_ids, mask_token_id), input_ids)


def masked_token_nll(logits: Tensor, target_ids: Tensor, loss_mask: Tensor) -> Tensor:
    if logits.ndim != target_ids.ndim + 1:
        raise ValueError(f"logits rank must be target rank + 1, got {logits.shape} vs {target_ids.shape}")
    if target_ids.shape != loss_mask.shape:
        raise ValueError(f"target_ids and loss_mask must match, got {target_ids.shape} vs {loss_mask.shape}")
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_nll = -log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    return token_nll * loss_mask.to(dtype=token_nll.dtype)
