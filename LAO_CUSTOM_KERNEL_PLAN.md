# LAO Exact-V1 Custom Kernel Plan

## Goal

Keep exact `v1 LAO` math while removing the dense `(T,T)` LAO bias path and the current stock-backend dependency.

Target representation:

- compact chunk scores `G[b,h,i,m] = q_lao[b,i,h] dot k_lao[b,m,h] / sqrt(d_kq)`
- shape: `[B, H, T, C]`
- `C = ceil(T / chunk_size)`
- chunk metadata:
  - `chunk_assignment[T]`
  - `chunk_offsets[C + 1]`

This preserves:

- zero-init equivalence
- prefix causality
- per-token query / completed-chunk key design
- exact `v1` behavior

## Current proof points

- `src/lao/attention.py` now computes compact `G` via `lao_chunk_scores(...)`
- `src/lao/custom_op.py` now registers `lao_attention_exact(...)` as a real PyTorch custom op
- `src/lao/cpp_extension.py` now provides a compiled-extension dispatch path under that custom op
- `lao_attention_from_chunk_scores(...)` is the direct future-operator-boundary reference path
- `lao_attention_chunk_oracle(...)` is the higher-level `AttentionPrior` wrapper around that exact chunk-decomposition view
- `lao_attention_from_chunk_scores(...)` now uses an exact streaming online-softmax formulation, which is closer to the eventual flash-style kernel shape
- `compare_lao_reference_impls.py` provides a reusable forward/gradient/runtime comparison harness for explicit vs compact-`G` reference implementations
- `exercise_lao_cpp_extension.py` proves the compiled CPU extension path locally
- `exercise_lao_cuda_extension.py` proves a naive CUDA forward extension on Spark
- `tests/unit/test_attention.py` proves:
  - `G` reconstructs the dense LAO bias exactly
  - oracle forward matches the explicit dense-bias path
  - oracle gradients match the explicit dense-bias path
  - custom-op forward matches the explicit dense-bias path
  - custom-op gradients match the chunk-score reference path
  - `torch.library.opcheck(...)` passes for the custom op
  - the custom op survives a local `torch.compile(fullgraph=True)` smoke
  - the compiled CPU extension matches the explicit reference locally
  - the naive CUDA forward extension builds and matches the explicit reference on Spark
- `tests/unit/test_lao_causality.py` still passes

## Operator contract

Suggested future op surface:

```python
lao_attention_exact(
    q,                # [B, Hq, T, D]
    k,                # [B, Hk or Hq, T, D]
    v,                # [B, Hk or Hq, T, D]
    chunk_scores,     # [B, Hq, T, C]
    chunk_assignment, # [T]
    chunk_offsets,    # [C + 1]
    *,
    enable_gqa: bool = False,
) -> y               # [B, Hq, T, D]
```

Non-negotiable semantics:

- ordinary causal masking on token positions
- ordinary within-chunk attention
- additive LAO score `G[..., i, chunk(j)]` only when `chunk(j) < chunk(i)`
- no partial-chunk summaries
- no dense LAO bias materialization
- chunk boundaries are explicit metadata, not reconstructed dynamically inside the op

## Forward design

Kernel-level view:

1. Tile ordinary attention over `QK^T`.
2. For a key tile wholly contained in chunk `m`, broadcast `G[..., i, m]` across that tile.
3. Apply the broadcast only when `m < chunk(i)`.
4. Keep `BLOCK_N` aligned to `chunk_size` or a clean divisor so tiles do not straddle chunk boundaries.

Equivalent oracle view:

For each query `i` and chunk `m`:

- compute chunk-local output `O_i,m`
- compute chunk-local log-normalizer `L_i,m`
- combine chunks with:

`O_i = sum_m softmax_m(L_i,m + 1[m < chunk(i)] * G_i,m) * O_i,m`

This oracle already exists locally and should stay the correctness reference.

## Backward design

Recommended split:

1. Custom kernel returns attention output and chunk-aggregated score gradient carrier:
   - `dG[b,h,i,m] = sum_{j in chunk m} dS[b,h,i,j]`
2. Recover LAO-factor gradients with ordinary GEMMs:
   - `dq_lao = dG @ k_lao`
   - `dk_lao = dG.transpose(-1, -2) @ q_lao`

This keeps the custom part limited to the attention core instead of writing a separate hand-derived LAO factor backward end to end.

## Development sequence

### Phase 1: local scaffolding

- keep the exact oracle and gradient tests green
- isolate the future operator contract from trainer code
- add small tensor-shape assertions around compact `G`

### Phase 2: operator scaffold

- keep `lao_attention_exact(...)` as the stable opaque operator surface
- keep it opt-in and exact while the implementation under it is still reference-quality
- use it as the swap point for later low-level kernels

### Phase 3: forward-only kernel prototype

- replace or refine the current naive CUDA forward extension under `lao_attention_exact(...)`
- keep output matched against `lao_attention_chunk_oracle(...)`
- move from scalar-thread correctness code to tile-aware kernels
- benchmark against current explicit path on a tiny fixed configuration

### Phase 4: backward path

- return or reconstruct `dG`
- route `dq_lao` / `dk_lao` through GEMMs
- verify gradients against the existing oracle tests

### Phase 5: Spark gate

Only after forward/backward correctness:

- run a tiny compile canary
- run matched baseline vs exact-v1 custom-kernel throughput probe
- only then reconsider a short sign-check

## What is closed

Do not spend more time on these unless the environment changes materially:

- explicit dense `(T,T)` LAO bias as the production route
- current FlexAttention Triton backend on Spark
- current Spark container's advertised Flex FLASH backend

Repo evidence already shows:

- explicit compiled LAO is still only about `0.309x` compiled baseline throughput
- current flex backward fails with mixed-dtype Triton issues
- bounded FLASH backend probes fail on the current container with `NameError('FLASH is not defined')`

## Immediate next tasks

1. Keep `lao_attention_from_chunk_scores(...)` and `lao_attention_chunk_oracle(...)` as the exact local references.
2. Preserve the current hybrid custom-op path:
   - warp-specialized CUDA forward for head-matched `head_dim <= 32`
   - eager-prewarm so extension load is not counted inside trainer steps
   - head-matched manual CUDA backward
   - GQA CUDA backward fallback through explicit dense-bias autograd
3. Treat the new Spark evidence as the state of play:
   - tiny compiled custom-op canaries are now competitive and even slightly ahead overall
   - moderate compiled 200-step custom-op canaries are viable
   - moderate compiled 2000-step custom-op canaries are still unstable, but they fail later and more gracefully than compiled explicit
4. Next optimization/stability work should target long-run compiled behavior, not basic correctness or first-use overhead.

## Current blocker

The remaining blocker is no longer throughput in the absolute sense; it is stability under longer compiled moderate runs.

Current Spark evidence:

- compiled explicit moderate `2000`-step canary reaches `NaN` by step `500`
- compiled custom-op moderate `2000`-step canary stays finite through `2000` but diverges badly:
  - `val_bpb:8.28347703`
  - `final_lao_k_proj_norm:40.42127228`

So the custom-kernel lane is now clearly the better execution path on this stack, but it still needs stabilization before a longer real run is justified.

## 2026-04-17 update

The stabilization work changed this read.

What changed:

- fixed LAO temperature (`LAO_SCORE_ALPHA`) plus LAO-only softcap (`LAO_BIAS_SOFTCAP`) repaired the catastrophic long-run failure mode on the moderate compiled lane
- the stabilized explicit path is now both faster than the custom-op path and essentially tied with it in capped val bpb

Current best moderate `2000`-step results on Spark:

- custom-op, scaled + softcap:
  - `step_avg:51.45ms`
  - `val_bpb:2.18461973`
- explicit, scaled + softcap:
  - `step_avg:45.50ms`
  - `val_bpb:2.18279377`
- explicit, scaled + softcap, `d_lao=64`:
  - `step_avg:59.05ms`
  - `val_bpb:2.18221975`
- baseline:
  - `step_avg:33.10ms`
  - `val_bpb:2.16919295`

Updated interpretation:

- custom-kernel work is no longer the highest-leverage immediate task for this use-case
- exact-v1 execution is now good enough to evaluate the architecture itself
- the current blocker is that stabilized exact-v1 still does not beat the matched baseline on the moderate Spark canary

That means the next decision is architectural / experimental, not systems-only:

1. continue bounded exact-v1 tuning because the gap to baseline is now small
2. stop exact-v1 here as a negative-to-inconclusive modeling result for this use-case
3. pivot to a nearby architecture while keeping the completed kernel/custom-op groundwork available if exact score-bias work becomes attractive again

## Resolution

The final bounded exact-v1 sweep was run on the stabilized explicit lane:

- `LAO_CHUNK_SIZE=16`, `LAO_BIAS_SOFTCAP=4`
  - `val_bpb:2.19267559`
  - `step_avg:43.68ms`
- `LAO_CHUNK_SIZE=16`, `LAO_BIAS_SOFTCAP=6`
  - `val_bpb:2.18870665`
  - `step_avg:40.68ms`

Neither beat the matched baseline (`2.16919295`).

So for this repo/use-case:

- exact-v1 should now be treated as negative-to-inconclusive
- further custom-kernel work is not justified as the next step
- if work continues, it should pivot to a nearby architecture rather than keep tuning exact-v1
