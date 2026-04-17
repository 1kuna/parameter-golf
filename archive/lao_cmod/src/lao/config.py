from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LAOConfig:
    chunk_size: int
    d_kq: int
    d_lao: int
    smoothing_steps: int
    num_heads: int
    score_alpha: float = 1.0
    bias_softcap: float = 0.0
    pooling_type: str = "mean"
    smoothing_kernel_size: int = 3

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if self.d_kq <= 0:
            raise ValueError(f"d_kq must be positive, got {self.d_kq}")
        if self.d_lao <= 0:
            raise ValueError(f"d_lao must be positive, got {self.d_lao}")
        if self.score_alpha <= 0:
            raise ValueError(f"score_alpha must be positive, got {self.score_alpha}")
        if self.bias_softcap < 0:
            raise ValueError(f"bias_softcap must be non-negative, got {self.bias_softcap}")
        if self.smoothing_steps < 0:
            raise ValueError(f"smoothing_steps must be non-negative, got {self.smoothing_steps}")
        if self.num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {self.num_heads}")
        if self.pooling_type != "mean":
            raise NotImplementedError(f"Unsupported pooling_type: {self.pooling_type}")
        if self.smoothing_kernel_size <= 0:
            raise ValueError(f"smoothing_kernel_size must be positive, got {self.smoothing_kernel_size}")
