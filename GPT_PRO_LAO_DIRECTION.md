# GPT Pro LAO Direction

Source: user-provided GPT Pro guidance on 2026-04-16.

## Follow-Up Guidance (Later 2026-04-16)

Source: second user-provided GPT Pro response after the custom-op lane matured.

### Updated Recommendation

Best next move: stabilize exact `v1` narrowly before doing more kernel work.

Ranking from GPT Pro:

1. narrow exact-v1 stabilization
2. attribution control run
3. deeper kernel work
4. stop at the current viability envelope

### Updated Read

- compile is no longer the blocker
- the custom-op lane now compiles cleanly
- tiny compiled canaries are slightly better on the custom-op path
- moderate compiled canaries are in the same performance class
- over `2000` steps, custom-op is materially less catastrophic than compiled explicit

Interpretation from GPT Pro:

- primary issue: LAO logit-scale instability / hyperparameter sensitivity
- secondary issue: possible compiled GQA-backward artifact
- much smaller chance: pure kernel/runtime corruption

### First Two Changes To Try

1. add a fixed LAO temperature:

`B_lao = alpha * (q_lao dot k_lao) / sqrt(d_lao)`

with fixed `alpha` in the `0.25` to `1.0` range

2. if that still drifts, soft-cap only the LAO bias:

`c * tanh(B_lao / c)`

with low-single-digit `c`

### Attribution Run Requested

Before deeper systems work, run a head-matched `2000`-step moderate canary:

- if head-matched is stable and true GQA is not, treat the remaining issue as a backward-path / systems problem
- if both drift, treat it as ordinary exact-v1 stabilization work

### Repo Follow-Through

Implemented after receiving this follow-up guidance:

- added fixed LAO score temperature through `LAO_SCORE_ALPHA` and shared `LAOConfig.score_alpha`
- changed LAO score computation from `dot / sqrt(d_kq)` to `alpha * dot / sqrt(d_lao)` via `AttentionPrior.score_scale`
- mirrored the same score scaling in the MLX path
- added local regression coverage proving chunk scores respect the configured fixed score scale
- launched the requested head-matched Spark compiled moderate `2000`-step control canary

## Follow-through result on the 2026-04-17 stabilization pass

The narrow stabilization advice was correct.

What changed materially:

- fixed LAO temperature repaired the catastrophic long-run failures
- LAO-only softcap repaired the remaining quality collapse
- the GQA backward fallback was not the primary issue; the head-matched control still diverged under scaled-only settings

Matched moderate compiled `2000`-step Spark results:

- head-matched custom-op, scaled only:
  - `val_bpb:8.42629626`
  - `final_lao_k_proj_norm:39.803844`
- true GQA custom-op, scaled only:
  - `val_bpb:2.33754929`
  - `final_lao_k_proj_norm:38.961025`
- explicit, scaled only:
  - `val_bpb:2.51452324`
  - `final_lao_k_proj_norm:4.009159`
- custom-op, scaled + `LAO_BIAS_SOFTCAP=4`:
  - `val_bpb:2.18461973`
  - `step_avg:51.45ms`
  - `final_lao_k_proj_norm:24.31298447`
- explicit, scaled + `LAO_BIAS_SOFTCAP=4`:
  - `val_bpb:2.18279377`
  - `step_avg:45.50ms`
  - `final_lao_k_proj_norm:24.59301376`
- explicit, scaled + `LAO_BIAS_SOFTCAP=4`, `LAO_SCORE_ALPHA=0.5`:
  - `val_bpb:2.18662316`
  - `step_avg:43.00ms`
  - `final_lao_k_proj_norm:7.39602804`
- explicit, scaled + `LAO_BIAS_SOFTCAP=4`, `LAO_D_LAO=64`:
  - `val_bpb:2.18221975`
  - `step_avg:59.05ms`
  - `model_params:606480`
- matched baseline:
  - `val_bpb:2.16919295`
  - `step_avg:33.10ms`
  - `model_params:592144`

Current interpretation:

- exact `v1 LAO` is now technically trainable and no longer blocked on raw stability
- the best current execution path on this stack is the stabilized explicit path, not the custom-op path
- the remaining blocker is model value on this use-case:
  - best bounded LAO result is still slightly worse than the matched baseline
  - stabilization moved the bottleneck from "can it run sanely?" to "can it beat baseline?"

## Final bounded sweep result

Follow-up guidance was:

1. try one last bounded exact-v1 sweep
2. use the stabilized explicit lane, not custom-op or Flex
3. test finer chunk granularity before giving up

Implemented:

- `LAO_CHUNK_SIZE=16`, `LAO_BIAS_SOFTCAP=4`
- `LAO_CHUNK_SIZE=16`, `LAO_BIAS_SOFTCAP=6`

Results:

- `lao_explicit_compile_chunk16_softcap4_20260417al`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.19267559`
  - `step_avg:43.68ms`
- `lao_explicit_compile_chunk16_softcap6_20260417am`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.18870665`
  - `step_avg:40.68ms`

Comparison:

- best earlier exact-v1: `2.18221975`
- matched baseline: `2.16919295`

Conclusion:

- the bounded exact-v1 sweep did not produce a winner
- exact-v1 should now be treated as negative-to-inconclusive for this use-case
- if work continues, it should pivot to a nearby architecture rather than keep tuning exact-v1

## Verdict

Exact `v1 LAO` is still viable, but not through the current explicit `(T,T)` bias path or the current Flex/Triton branch as a production route.

- compiled explicit path is still only about `0.31x` baseline throughput
- current Flex/Triton attempt fails in backward on Spark
- longer canaries on the current path are not justified by the signal so far

## Best Exact Path

Use a custom flash-style attention kernel with a compact chunk-bias tensor, not dense `(T,T)` bias.

Precompute:

`G[b,h,i,m] = q_lao[b,h,i] dot k_lao[b,h,m]`

with shape `[B, H, T, C]`, where `C = T / chunk_size`.

Then inside attention:

- for key `j` in chunk `m`
- add `G[..., i, m]`
- only when `m < chunk(i)`

This keeps v1 math exact, preserves zero-init equivalence, preserves prefix causality, and avoids dense bias materialization.

## Bounded Stock-Backend Probe

The only stock fused route still worth a bounded test is:

- `FlexAttention`
- `kernel_options={"BACKEND": "FLASH"}`

on a newer stack, with strict dtype hygiene.

If that does not give a clean backward and obvious speed progress quickly, stop.

## Suggested Implementation Steps

1. Refactor the LAO path around compact `G=[B,H,T,C]` and add an exact oracle against the explicit dense-bias reference.
2. Build a forward-only custom kernel that takes `Q,K,V,G`, uses ordinary causal masking, and broadcasts `G[..., i, chunk(j)]` across each key tile only when `chunk(j) < chunk(i)`.
3. In backward, produce `dG[b,h,i,m] = sum_{j in chunk m} dS[b,h,i,j]`, then recover:
   - `dq_lao = dG @ k_lao`
   - `dk_lao = dG^T @ q_lao`

## Why Current Flex Is Failing

Current failures look like backend immaturity in compiled mixed-precision FlexAttention, not a sign that LAO is mathematically incompatible.

The recommendation is:

- do not keep grinding the current Flex/Triton backend
- only try the newer Flex FLASH backend once as a bounded probe

## Exact Equivalent Reparameterization

There is an exact equivalent view:

- compute chunk-local base attention outputs `O_i,m`
- compute chunk-local log-normalizers `L_i,m`
- combine via:

`O_i = sum_m softmax_m( L_i,m + 1[m < chunk(i)] * G_i,m ) * O_i,m`

This is mathematically identical to v1.

It is useful as:

- a correctness oracle
- a clean backward derivation target

## Approximate Pivot If Exact v1 Fails

Closest practical approximate pivot:

- keep standard fused causal attention unchanged
- add a second small attention branch from `q_lao[i]` to completed-chunk memory tokens only
- inject that branch with a zero-init residual gate

This preserves:

- causality
- completed-chunk-only memory
- zero-init equivalence

but it is not exact v1.

## Recommendation

1. Keep pushing exact v1 with custom kernels.
2. First do one tightly bounded experiment on newer Flex FLASH backend.
3. If that does not work quickly, stop and move to custom FA4 / CuTeDSL or custom CUDA-style flash kernel work centered on compact `G=[B,H,T,C]`.

## Repo Follow-Through

Implemented after receiving this guidance:

- added compact `G=[B,H,T,C]` helper in `src/lao/attention.py`
- added `src/lao/custom_op.py` with a real exact-v1 `torch.library` custom op boundary
- added `lao_attention_from_chunk_scores(...)` as the future operator-boundary reference path
- added `lao_attention_chunk_oracle(...)` as the exact `AttentionPrior` wrapper
- extended `AttentionPrior` with explicit `chunk_offsets` metadata so the reference/custom-op path can slice `K,V` by chunk directly
- added local tests proving:
  - compact `G` reconstructs the dense LAO bias
  - forward output matches the explicit dense-bias LAO path
  - gradients match the explicit dense-bias LAO path
  - the custom op passes `torch.library.opcheck(...)`
- added a compiled CPU extension path and proved it against the exact reference locally
- added a naive CUDA forward extension path and proved it against the exact reference on Spark
- ran the bounded Flex FLASH backend probe on Spark and confirmed the current container still fails before use:
  - `NameError('FLASH is not defined')`
