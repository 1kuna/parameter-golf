from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MDLMTokenizerSpec:
    vocab_size: int = 1024
    bos_token_id: int = 0
    pad_token_id: int = 1
    eos_token_id: int = 2
    mask_token_id: int = 3
    learned_bpe_pieces: int = 1020

    def __post_init__(self) -> None:
        token_ids = [self.bos_token_id, self.pad_token_id, self.eos_token_id, self.mask_token_id]
        if len(set(token_ids)) != len(token_ids):
            raise ValueError(f"special token IDs must be unique, got {token_ids}")
        if self.learned_bpe_pieces != self.vocab_size - len(token_ids):
            raise ValueError(
                "learned_bpe_pieces must match vocab_size minus special tokens, "
                f"got vocab_size={self.vocab_size} learned_bpe_pieces={self.learned_bpe_pieces}"
            )


DEFAULT_MDLMTOKENIZER_SPEC = MDLMTokenizerSpec()


@dataclass(frozen=True)
class MDLMModelShape:
    num_layers: int = 11
    model_dim: int = 512
    mlp_mult: float = 3.5
    num_heads: int = 8
    tie_embeddings: bool = True

    @property
    def mlp_hidden_dim(self) -> int:
        return int(self.model_dim * self.mlp_mult)
