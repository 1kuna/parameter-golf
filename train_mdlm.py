from __future__ import annotations

import logging

from src.mdlm import DEFAULT_MDLMTOKENIZER_SPEC, MDLMModelShape, MDLMPrototypeConfig


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    tokenizer_spec = DEFAULT_MDLMTOKENIZER_SPEC
    model_shape = MDLMModelShape()
    prototype = MDLMPrototypeConfig()
    logging.info(
        "mdlm_scaffold tokenizer:vocab=%s bos=%s pad=%s eos=%s mask=%s learned_pieces=%s",
        tokenizer_spec.vocab_size,
        tokenizer_spec.bos_token_id,
        tokenizer_spec.pad_token_id,
        tokenizer_spec.eos_token_id,
        tokenizer_spec.mask_token_id,
        tokenizer_spec.learned_bpe_pieces,
    )
    logging.info(
        "mdlm_scaffold model:num_layers=%s model_dim=%s mlp_hidden_dim=%s num_heads=%s tie_embeddings=%s",
        model_shape.num_layers,
        model_shape.model_dim,
        model_shape.mlp_hidden_dim,
        model_shape.num_heads,
        model_shape.tie_embeddings,
    )
    logging.info(
        "mdlm_scaffold prototype:mask_token_id=%s schedule_floor=%s",
        prototype.mask_token_id,
        prototype.schedule_floor,
    )
    logging.info("mdlm_scaffold status=prototype_only")


if __name__ == "__main__":
    main()
