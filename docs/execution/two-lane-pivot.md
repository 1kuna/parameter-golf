# Two-Lane Pivot Execution Spec

This is the canonical execution document for the post-LAO pivot. The imported handoff plan lives at `docs/handoffs/parameter-golf-continuation-plan-2026-04-17.md`; this file is the shorter working spec for implementation.

## Active lanes

### Record lane

- Keep `train_gpt.py` as the active causal trainer.
- Add an eval-only `BackoffNgramMixer` on top of the trained neural base.
- Enforce score-first, update-after semantics.
- Start with n-gram orders 2-4 and fixed global weights.
- Require legality tests before any larger screening run.

### Non-record lane

- Build MDLM as a separate stack under `src/mdlm/` with its own `train_mdlm.py` entrypoint.
- Lock tokenizer semantics:
  - `VOCAB_SIZE=1024`
  - `BOS=0`
  - `PAD=1`
  - `EOS=2`
  - `MASK=3`
  - `1020` learned BPE pieces
- Treat `val_var_bpb` as part of the method, not a logging detail.
- Do not start full MDLM training until the scorer is exact and prototype checks pass.

## Current implementation boundary

- The full LAO/CMOD family is archived under `archive/lao_cmod/`.
- The active repo surface is baseline causal training plus:
  - shared exact scoring utilities
  - record-lane mixer scaffold
  - MDLM scorer/prototype scaffold

## Immediate next actions

1. Use the eval-only `BackoffNgramMixer` hook for cheap record-lane screening.
2. Keep MDLM work focused on scorer exactness, masking semantics, and prototype bookkeeping.
3. Do not spend new expensive GPU time until:
   - mixer legality tests pass, and
   - MDLM scorer/prototype tests pass.

## References

- Imported handoff: `docs/handoffs/parameter-golf-continuation-plan-2026-04-17.md`
- LAO postmortem: `docs/handoffs/parameter-golf-lao-postmortem-2026-04-17.md`
- Archived LAO/CMOD notes: `archive/lao_cmod/docs/`
