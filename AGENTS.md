# Agent instructions for parameter-golf-lao

## Priorities (in order)
1. Correctness. Unit tests must pass before moving on.
2. **Causality.** The prefix-causality contract on LAO is non-negotiable. Any change that breaks `test_lao_causality.py` must be reverted.
3. Parameter efficiency. Every added param should have a reason.
4. Speed. Prefer the simpler implementation that passes the gate.
5. Code clarity. This will be read by human reviewers.

## Conventions
- All new modules go in `src/`. Submission artifact is assembled from `src/` into `train_gpt.py`.
- Use `nn.Module` from torch. No flax, no keras.
- Avoid `einops` in `train_gpt.py` (the submission artifact) unless it saves enough bytes to justify the import cost.
- Shapes in comments: `# [B, T, H, D]`
- No print statements in `train_gpt.py`. Use logging that can be redirected.
- No external network calls anywhere.
- LAO emits a **factored** bias representation (per-token `Q_lao` + per-completed-chunk `K_lao` + chunk metadata). Never materialize a dense (T, T) tensor in production code paths. Bias is computed inline as `Q_lao[i, h] · K_lao[chunk(j), h]^T` for cross-chunk pairs. Dense materialization is only acceptable inside test fixtures with small T.

## If stuck
- Ship a simpler version that passes the gate. Mark with `# TODO: LAO-{issue-id}`.
- If a design decision in the spec is ambiguous, pick the simpler option and document the choice in a code comment.
- If a phase gate can't be passed in reasonable time, stop and summarize what blocked you.

## Don't
- Don't break the prefix-causality of LAO. The token-level causality test (`test_lao_causality.py`) must always pass — it tests the actual `B(i, j)` consumed by attention, not just internal tensors.
- Don't revert to the rejected static `s[h, a, b]` chunk-pair design. It has a hidden causality leak (chunk `a`'s feature pools tokens at positions `> i` for token `i` inside chunk `a`). v1 uses per-token Q × completed-chunk K specifically to avoid this.
- Don't compute chunk summaries from partial chunks. A chunk's summary `c_b` is computed only after chunk `b` is fully observed, never with current-chunk partial features.
- Don't remove the zero-init equivalence property (LAO at init == vanilla transformer at init). The convention is to zero-init `K_proj`; if you change which projection is zero-initialized, document why and make sure B = 0 still holds at init.
- Don't claim upstream LAO weights receive gradient at step 1. They receive gradient at step 2 onward (after the zero-init projection first updates). This is correct behavior (one-step warmup, ReZero pattern), just be precise about it.
- Don't make LAO per-layer without explicit user approval (param budget).
- Don't add auxiliary losses in Phase 2-6. Revisit in Phase 7.
- Don't optimize the baseline's data loading or optimizer. Keep the experimental variable isolated.
- Don't materialize the dense (T,T) bias matrix in production. Bias is computed inline in attention as `Q_lao[i, h] · K_lao[chunk(j), h]^T`.
- Don't add Option A (low-rank) or Option C (conditional ALiBi) to v1. They are post-MVP only.
- Don't add within-chunk LAO bias to v1. Cross-chunk only. Within-chunk falls back to vanilla QK^T.
- Don't add per-token keys to v1. Keys are per-completed-chunk only. Per-token keys are post-MVP.
- Don't break fused attention kernels silently. If the LAO bias path forces materialized attention scores, throughput will tank. Throughput probe in Phase 3 catches this; if it fails, investigate before proceeding.
- Don't count code as compressed bytes. Code is raw UTF-8 per the challenge rules. Only weights are compressed.
