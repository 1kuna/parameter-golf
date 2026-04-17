# Spark Canary Results (2026-04-16)

Host:

- machine: `spark-678f`
- gpu: `NVIDIA GB10`
- architecture: `aarch64`

Environment notes:

- host Python stacks were CPU-only
- working GPU path used the preloaded container `nvcr.io/nvidia/pytorch:25.11-py3`
- extra Python dependency needed by the repo:
  - installed `sentencepiece` into repo-local `.container_deps/`
  - container runs used `PYTHONPATH=/workspace/parameter-golf/.container_deps`

## Development changes made before the canaries

1. Added `ENABLE_TORCH_COMPILE` to `train_gpt.py`.
2. Defaulted `ENABLE_TORCH_COMPILE=0` when `USE_LAO=1`.
3. Added `VAL_TOKEN_LIMIT` to `train_gpt.py` and `train_gpt_mlx.py` so Spark canaries do not spend minutes on full validation.
4. Replaced the LAO smoothing path with a compile-safe fixed left-only average.
5. Replaced scatter-based chunk pooling with reshape-plus-mask chunk means.

Reason:

- the LAO path failed under `torch.compile(fullgraph=True)` on GB10 with a Dynamo guard failure in the LAO smoothing path
- after fixing smoothing, the LAO path still failed under compile until chunk pooling was rewritten to avoid dynamic scatter/view patterns
- full validation over the 62M-token val split made canaries unnecessarily expensive for iteration

## Dataset caveat

This Spark repo currently has:

- `train_shards:1`
- not the full cached challenge training split

So these are valid functionality / throughput / sign canaries, not meaningful challenge-quality numbers.

## Runs

### 1. Baseline smoke, compiled, capped validation

Command shape:

```bash
RUN_ID=lao_baseline_smoke_20260416b
ITERATIONS=10
WARMUP_STEPS=0
VAL_LOSS_EVERY=0
VAL_TOKEN_LIMIT=1048576
TRAIN_BATCH_TOKENS=65536
```

Results:

- `torch_compile:True`
- `step:10/10 train_time:43285ms step_avg:4328.47ms`
- steady-state estimate from steps 2-10:
  - `(43279 - 39898) / 9 = 375.67 ms/step`
- capped val:
  - `val_bpb:5.8961`
- int8+zlib roundtrip:
  - `val_bpb:6.22254312`
- final artifact size:
  - `5234032` bytes

### 2. LAO smoke, uncompiled, capped validation

Command shape:

```bash
RUN_ID=lao_smoke_20260416c
USE_LAO=1
LAO_CHUNK_SIZE=64
LAO_D_KQ=16
LAO_D_LAO=128
LAO_SMOOTHING_STEPS=1
ITERATIONS=10
WARMUP_STEPS=0
VAL_LOSS_EVERY=0
VAL_TOKEN_LIMIT=1048576
TRAIN_BATCH_TOKENS=65536
```

Results:

- `torch_compile:False`
- `step:10/10 train_time:34715ms step_avg:3471.52ms lao_k_proj_norm:0.286942`
- steady-state estimate from steps 2-10:
  - `(34710 - 4086) / 9 = 3402.67 ms/step`
- capped val:
  - `val_bpb:3.6871`
- int8+zlib roundtrip:
  - `val_bpb:3.80653514`
- final `lao_k_proj_norm`:
  - `0.28694186`
- final artifact size:
  - `5577848` bytes

### 3. LAO frozen-`k_proj` smoke, uncompiled, capped validation

Command shape:

```bash
RUN_ID=lao_frozen_smoke_20260416a
USE_LAO=1
LAO_FREEZE_K_PROJ=1
LAO_CHUNK_SIZE=64
LAO_D_KQ=16
LAO_D_LAO=128
LAO_SMOOTHING_STEPS=1
ITERATIONS=10
WARMUP_STEPS=0
VAL_LOSS_EVERY=0
VAL_TOKEN_LIMIT=1048576
TRAIN_BATCH_TOKENS=65536
```

Results:

- `torch_compile:False`
- `step:10/10 train_time:34696ms step_avg:3469.60ms lao_k_proj_norm:0.000000`
- capped val:
  - `val_bpb:3.6884`
- int8+zlib roundtrip:
  - `val_bpb:3.80757547`
- final `lao_k_proj_norm`:
  - `0.00000000`
- final artifact size:
  - `5551077` bytes

### 4. LAO smoke, compiled, capped validation

Command shape:

```bash
RUN_ID=lao_smoke_20260416e
USE_LAO=1
ENABLE_TORCH_COMPILE=1
LAO_CHUNK_SIZE=64
LAO_D_KQ=16
LAO_D_LAO=128
LAO_SMOOTHING_STEPS=1
ITERATIONS=10
WARMUP_STEPS=0
VAL_LOSS_EVERY=0
VAL_TOKEN_LIMIT=1048576
TRAIN_BATCH_TOKENS=65536
```

Results:

- `torch_compile:True`
- compile no longer crashes; training completed end-to-end
- `step:10/10 train_time:67869ms step_avg:6786.91ms lao_k_proj_norm:0.087793`
- steady-state estimate from steps 2-10:
  - `(67869 - 56932) / 9 = 1215.22 ms/step`
- capped val:
  - `val_bpb:7.3720`
- int8+zlib roundtrip:
  - `val_bpb:7.67552384`
- final `lao_k_proj_norm`:
  - `0.08779278`
- final artifact size:
  - `5418792` bytes

### 5. LAO frozen-`k_proj` smoke, compiled, capped validation

Command shape:

```bash
RUN_ID=lao_frozen_smoke_20260416b
USE_LAO=1
ENABLE_TORCH_COMPILE=1
LAO_FREEZE_K_PROJ=1
LAO_CHUNK_SIZE=64
LAO_D_KQ=16
LAO_D_LAO=128
LAO_SMOOTHING_STEPS=1
ITERATIONS=10
WARMUP_STEPS=0
VAL_LOSS_EVERY=0
VAL_TOKEN_LIMIT=1048576
TRAIN_BATCH_TOKENS=65536
```

Results:

- `torch_compile:True`
- `step:10/10 train_time:68533ms step_avg:6853.27ms lao_k_proj_norm:0.000000`
- steady-state estimate from steps 2-10:
  - `(68533 - 57570) / 9 = 1218.11 ms/step`
- capped val:
  - `val_bpb:7.4058`
- int8+zlib roundtrip:
  - `val_bpb:7.70863944`
- final `lao_k_proj_norm`:
  - `0.00000000`
- final artifact size:
  - `5392190` bytes

### 6. Tiny eager-vs-compiled equivalence probe

Probe:

- tiny 2-layer LAO model on Spark GPU
- compared eager vs `torch.compile(fullgraph=True)` on the same random batch

Results:

- `max_abs_logits_diff: 0.0`
- `eager_loss: 4.174140930175781`
- `compiled_loss: 4.174140930175781`
- `loss_diff: 0.0`

### 7. Tiny eager-vs-compiled training harness

Probe:

- used `compare_lao_compile.py`
- tiny 2-layer LAO model on Spark GPU
- same fixed batches, same optimizer split, compared eager vs compiled over 3 update steps

Results:

- `max_loss_diff: 0.000507354736328125`
- `max_state_diff_name: blocks.0.mlp_scale`
- `max_state_diff: 0.06545084714889526`
- `eager_k_proj_norm: 0.24917319416999817`
- `compiled_k_proj_norm: 0.2480885237455368`

Interpretation:

- compiled training is close to eager on a controlled tiny harness
- this does not prove bitwise identity, but it argues against a gross compile-only learning failure

### 8. Schedule confound discovered after the first compiled pass

Important finding:

- the short Spark canaries were still running with:
  - `MAX_WALLCLOCK_SECONDS=600`
  - `WARMDOWN_ITERS=1200`
- in `train_gpt.py`, that activates a wallclock-based LR warmdown:
  - slower runs get smaller learning rates even if they take the same number of steps
- this strongly confounded the earlier eager-vs-compiled quality read, because compiled LAO is much slower than baseline

So the next canaries disabled the wallclock confound:

- `MAX_WALLCLOCK_SECONDS=0`
- `WARMDOWN_ITERS=0`

### 9. LAO smoke, compiled, capped validation, no wallclock warmdown

Command shape:

```bash
RUN_ID=lao_smoke_20260416f
USE_LAO=1
ENABLE_TORCH_COMPILE=1
LAO_CHUNK_SIZE=64
LAO_D_KQ=16
LAO_D_LAO=128
LAO_SMOOTHING_STEPS=1
ITERATIONS=10
WARMUP_STEPS=0
VAL_LOSS_EVERY=0
VAL_TOKEN_LIMIT=1048576
TRAIN_BATCH_TOKENS=65536
MAX_WALLCLOCK_SECONDS=0
WARMDOWN_ITERS=0
```

Results:

- `torch_compile:True`
- `step:10/10 train_time:68912ms step_avg:6891.16ms lao_k_proj_norm:1.064028`
- steady-state estimate from steps 2-10:
  - `(68912 - 57931) / 9 = 1220.11 ms/step`
- capped val:
  - `val_bpb:3.5736`
- int8+zlib roundtrip:
  - `val_bpb:3.57334645`
- final `lao_k_proj_norm`:
  - `1.06402791`

### 10. LAO frozen-`k_proj` smoke, compiled, capped validation, no wallclock warmdown

Command shape:

```bash
RUN_ID=lao_frozen_smoke_20260416c
USE_LAO=1
ENABLE_TORCH_COMPILE=1
LAO_FREEZE_K_PROJ=1
LAO_CHUNK_SIZE=64
LAO_D_KQ=16
LAO_D_LAO=128
LAO_SMOOTHING_STEPS=1
ITERATIONS=10
WARMUP_STEPS=0
VAL_LOSS_EVERY=0
VAL_TOKEN_LIMIT=1048576
TRAIN_BATCH_TOKENS=65536
MAX_WALLCLOCK_SECONDS=0
WARMDOWN_ITERS=0
```

Results:

- `torch_compile:True`
- `step:10/10 train_time:69747ms step_avg:6974.67ms lao_k_proj_norm:0.000000`
- capped val:
  - `val_bpb:3.5542`
- int8+zlib roundtrip:
  - `val_bpb:3.55524445`
- final `lao_k_proj_norm`:
  - `0.00000000`

### 11. LAO smoke, eager, capped validation, no wallclock warmdown

Command shape:

```bash
RUN_ID=lao_smoke_20260416g
USE_LAO=1
ENABLE_TORCH_COMPILE=0
LAO_CHUNK_SIZE=64
LAO_D_KQ=16
LAO_D_LAO=128
LAO_SMOOTHING_STEPS=1
ITERATIONS=10
WARMUP_STEPS=0
VAL_LOSS_EVERY=0
VAL_TOKEN_LIMIT=1048576
TRAIN_BATCH_TOKENS=65536
MAX_WALLCLOCK_SECONDS=0
WARMDOWN_ITERS=0
```

Results:

- `torch_compile:False`
- `step:10/10 train_time:34750ms step_avg:3474.97ms lao_k_proj_norm:1.399512`
- capped val:
  - `val_bpb:3.5548`
- int8+zlib roundtrip:
  - `val_bpb:3.55572493`
- final `lao_k_proj_norm`:
  - `1.39951181`

### 12. LAO frozen-`k_proj` smoke, eager, capped validation, no wallclock warmdown

Command shape:

```bash
RUN_ID=lao_frozen_smoke_20260416d
USE_LAO=1
ENABLE_TORCH_COMPILE=0
LAO_FREEZE_K_PROJ=1
LAO_CHUNK_SIZE=64
LAO_D_KQ=16
LAO_D_LAO=128
LAO_SMOOTHING_STEPS=1
ITERATIONS=10
WARMUP_STEPS=0
VAL_LOSS_EVERY=0
VAL_TOKEN_LIMIT=1048576
TRAIN_BATCH_TOKENS=65536
MAX_WALLCLOCK_SECONDS=0
WARMDOWN_ITERS=0
```

Results:

- `torch_compile:False`
- `step:10/10 train_time:34757ms step_avg:3475.71ms lao_k_proj_norm:0.000000`
- capped val:
  - `val_bpb:3.5572`
- int8+zlib roundtrip:
  - `val_bpb:3.55819956`
- final `lao_k_proj_norm`:
  - `0.00000000`

### 13. Experimental flex-attention LAO path

Implementation work:

- added an experimental `LAO_USE_FLEX_ATTENTION=1` path
- kept it compile-only
- used a causal `BlockMask`
- rewrote the flex score path to use a compact `[B, H, T, K]` chunk-score tensor so the score hook stayed pointwise
- added cache priming before `torch.compile(...)`

Result on Spark:

- compile still fails in backward on `nvcr.io/nvidia/pytorch:25.11-py3`
- failure is inside Triton-generated flex-attention backward kernels, not in the Python LAO code
- recurrent error:
  - `AssertionError: Both operands must be same dtype. Got fp32 and bf16`
  - raised while compiling flex-attention backward (`dp = tl.dot(do, vT, ...)`)

Conclusion:

- this flex path is not production-safe on the current Spark/container stack
- it remains in the repo only as an explicit opt-in experiment
- default behavior was reset so `LAO_USE_FLEX_ATTENTION` is off unless explicitly enabled

### 14. Bounded Flex FLASH backend probe

Goal:

- test the one remaining stock fused path suggested for exact v1:
  - `FlexAttention`
  - `kernel_options={"BACKEND": "FLASH"}`

Probe shape:

- tiny toy score-mod example
- bf16
- head_dim `64`
- compile enabled
- no LAO-specific training loop needed

Result on Spark:

- codegen still fails on the current `nvcr.io/nvidia/pytorch:25.11-py3` stack
- representative failure:
  - `NameError('FLASH is not defined')`

Interpretation:

- the advertised FLASH backend is not usable in practice on the current container, even on a minimal non-LAO probe
- this closes the stock-backend route for now
- further exact-v1 progress should target a custom kernel path, not more PyTorch flex backend debugging

### 15. Local compact-G exactness harness

Follow-up local work after the Spark backend dead end:

- refactored LAO bias factoring around compact chunk scores `G=[B,H,T,C]`
- added an exact chunk-decomposition oracle in `src/lao/attention.py`
- added local tests proving:
  - compact `G` reconstructs the dense LAO bias exactly
  - oracle forward matches explicit dense-bias LAO attention
  - oracle gradients match explicit dense-bias LAO attention

This is the correctness anchor for future custom-kernel work.

### 16. Compiled extension smokes

Follow-up work after the custom-op scaffold:

- added a compiled CPU extension path for local proof
- added a naive CUDA forward extension path for Spark proof
- kept both behind the existing exact-v1 custom-op surface

Spark CUDA results:

- `exercise_lao_cuda_extension.py` built the CUDA extension inside the NVIDIA container and matched the exact reference:
  - `forward_max_abs: 2.384185791015625e-07`
- `compare_lao_reference_impls.py` with `LAO_USE_CPP_EXTENSION=1` on CUDA matched through the real custom-op wrapper:
  - `custom_op_forward_max_abs: 2.384185791015625e-07`
  - `custom_op_grad_max_abs: 3.646593540906906e-06`

Interpretation:

- the compiled native-code lane is now real on Spark
- this is still a correctness prototype, not a throughput result
- the current CUDA kernel is intentionally naive and should be treated as the baseline for later optimization, not the finish line

## Readout

### Positive signals

- LAO is functionally live on Spark.
- `k_proj` wakes up on-device when trainable.
- Active LAO slightly beats frozen LAO on the capped canary:
  - capped val improvement: about `0.0013 bpb`
  - roundtrip val improvement: about `0.0010 bpb`
- The compile crash is fixed.
- Compiled active LAO also beats compiled frozen LAO on the capped canary:
  - capped val improvement: about `0.0338 bpb`
  - roundtrip val improvement: about `0.0331 bpb`
- Compiled LAO throughput improved materially versus the earlier uncompiled LAO path:
  - old LAO steady-state: about `3402.67 ms/step`
  - compiled LAO steady-state: about `1215.22 ms/step`
  - speedup: about `2.80x`
- Tiny eager-vs-compiled forward/loss equivalence is exact on a controlled probe.
- The earlier apparent compiled-quality collapse was mostly a canary schedule confound.
- Under fair no-wallclock short canaries, eager and compiled active LAO are in the same range:
  - compiled active no-wallclock: `3.5736`
  - eager active no-wallclock: `3.5548`
- The best-throughput-looking next idea, flex attention, is currently blocked by a backend/compiler failure rather than LAO math.
- Compact `G=[B,H,T,C]` now has a direct exact oracle and gradient harness locally, which derisks custom-kernel work.

### Negative signals

- Throughput is the blocker.
- Comparing steady-state per-step time:
  - baseline compiled: about `375.67 ms/step`
  - LAO active uncompiled: about `3402.67 ms/step`
  - LAO active compiled: about `1215.22 ms/step`
- Throughput ratio:
  - uncompiled LAO vs baseline compiled: about `0.110`
  - compiled LAO vs baseline compiled: about `0.309`

- The compiled short-horizon canary is still much worse than the eager short-horizon canary:
  - eager active LAO capped val: `3.6871`
  - compiled active LAO capped val: `7.3720`
- After removing the wallclock confound, the active-vs-frozen delta is tiny and inconsistent:
  - compiled no-wallclock: active is worse than frozen by about `0.0194 bpb`
  - eager no-wallclock: active is better than frozen by about `0.0024 bpb`
- That makes the 10-step sign signal effectively inconclusive.
- The experimental flex-attention route currently hard-fails in backward on Spark, so it does not yet improve the throughput story.
- The bounded Flex FLASH backend probe also fails on the current Spark container, so the remaining stock fused route is closed on this stack.
- A native compiled CUDA extension now builds and matches the exact reference on Spark tiny shapes, so the custom-kernel lane is no longer hypothetical.

This is far below the previously stated viability bar (`>= 0.7`).

## Conclusion

Current status:

- **Signal:** weakly positive on the tiny capped canary
- **Compile stability:** repaired for the current LAO path
- **Throughput:** improved materially but still decisively below the viability bar
- **Quality under compile:** no longer looks catastrophically broken once the wallclock confound is removed
- **Short-horizon sign:** inconclusive; active-vs-frozen deltas are too small and inconsistent to justify longer runs
- **Experimental flex route:** not viable on the current Spark container because the fused backward compile fails

Next likely directions:

1. Keep LAO mathematically identical, but move the effort to optimizing the now-working custom kernel path centered on compact `G=[B,H,T,C]`.
2. Treat `MAX_WALLCLOCK_SECONDS=0` and `WARMDOWN_ITERS=0` as mandatory for future short sign-check canaries.
3. Use the local chunk-oracle forward/gradient tests as the exactness harness for any future custom operator.
4. Do not spend longer-run budget until throughput improves materially; the fair 10-step sign signal is too weak to justify it.

## Follow-up results after the custom-op / native-kernel lane matured

### 17. Tiny eager exact-v1 custom-op canaries after native-kernel + prewarm work

Matched tiny trainer config:

```bash
NUM_LAYERS=2
MODEL_DIM=64
NUM_HEADS=4
NUM_KV_HEADS=2
MLP_MULT=2
TRAIN_SEQ_LEN=64
TRAIN_BATCH_TOKENS=2048
VAL_TOKEN_LIMIT=65536
LAO_CHUNK_SIZE=16
LAO_D_KQ=4
LAO_D_LAO=16
```

Results:

- eager explicit canary (`lao_explicit_train_canary_20260416q`)
  - `step:10/10 train_time:1127ms step_avg:112.75ms`
  - `val_bpb:3.56309294`
- eager custom-op canary (`lao_customop_train_canary_20260416r`)
  - `LAO_USE_CUSTOM_OP=1`
  - `LAO_USE_CPP_EXTENSION=1`
  - `lao_custom_op_prewarm:cpp_extension_ready`
  - `step:10/10 train_time:1347ms step_avg:134.69ms`
  - `val_bpb:3.56282595`

Interpretation:

- exact-v1 custom-op eager is now about `0.837x` the eager explicit path on the real trainer lane
- the short-horizon quality signal is effectively tied

### 18. Tiny compiled exact-v1 custom-op canaries

Matched tiny compiled canaries with the same config as section 17:

- compiled explicit 50-step canary (`lao_explicit_compile_canary_20260416v`)
  - `step:50/50 train_time:19918ms step_avg:398.36ms`
  - `val_bpb:3.08927586`
- compiled custom-op 50-step canary (`lao_customop_compile_canary_20260416w`)
  - `LAO_USE_CUSTOM_OP=1`
  - `LAO_USE_CPP_EXTENSION=1`
  - `lao_custom_op_prewarm:cpp_extension_ready`
  - `step:50/50 train_time:19134ms step_avg:382.67ms`
  - `val_bpb:3.08734686`

Interpretation:

- once compile is amortized behind the opaque custom-op boundary, tiny compiled exact-v1 is slightly faster overall than compiled explicit on this Spark lane
- capped val bpb is also slightly better for the custom-op path

### 19. Moderate compiled canaries

Matched moderate compiled config:

```bash
NUM_LAYERS=4
MODEL_DIM=128
NUM_HEADS=4
NUM_KV_HEADS=2
MLP_MULT=2
TRAIN_SEQ_LEN=128
TRAIN_BATCH_TOKENS=8192
VAL_TOKEN_LIMIT=65536
LAO_CHUNK_SIZE=32
LAO_D_KQ=8
LAO_D_LAO=128
```

200-step results:

- compiled explicit (`lao_explicit_compile_canary_20260416z`)
  - `step:200/200 train_time:33477ms step_avg:167.38ms`
  - `val_bpb:2.63607528`
- compiled custom-op (`lao_customop_compile_canary_20260416aa`)
  - `step:200/200 train_time:38807ms step_avg:194.04ms`
  - `val_bpb:2.48519073`

Interpretation:

- moderate compiled exact-v1 custom-op is slower than compiled explicit at 200 steps
- but it still trains meaningfully and achieves better capped val bpb over that horizon

### 20. Long compiled stability probe on the moderate config

2000-step results on the same moderate compiled config:

- compiled explicit (`lao_explicit_compile_canary_20260416ab`)
  - `step:500/2000 train_loss:nan`
  - `step:2000/2000 val_bpb:nan`
  - `final_lao_k_proj_norm:nan`
- compiled custom-op (`lao_customop_compile_canary_20260416ac`)
  - `step:500/2000 train_loss:3.9591`
  - `step:1000/2000 train_loss:11.7557`
  - `step:1500/2000 train_loss:12.6248`
  - `step:2000/2000 train_loss:14.5231`
  - `step:2000/2000 val_bpb:8.28347703`
  - `final_lao_k_proj_norm:40.42127228`

Interpretation:

- compiled explicit is outright unstable on this moderate long canary and reaches `NaN`
- compiled custom-op is materially better in that it stays finite through `2000` steps
- but compiled custom-op is still not stable enough for a longer real run, because the LAO `k_proj` norm blows up and validation degrades badly

## Updated read

- the exact-v1 custom-op lane is no longer blocked on "can it compile?" or "is it hopelessly slower?"
- the new blocker is long-run compiled stability on moderate shapes
- on the current stack, the custom-op lane is already a better execution path than compiled explicit for stability, but it is not yet a fully cleared long-run route

## 21. GPT-Pro-guided stabilization: fixed LAO temperature

Follow-up implementation:

- changed LAO score computation from `dot / sqrt(d_kq)` to `LAO_SCORE_ALPHA * dot / sqrt(d_lao)`
- kept the change isolated to the LAO branch
- launched the requested head-matched `2000`-step control

Head-matched custom-op control (`lao_customop_compile_headmatched_20260416ad`):

- `step:500/2000 train_loss:3.9188 lao_k_proj_norm:4.720411 step_avg:89.58ms`
- `step:1000/2000 train_loss:6.6162 lao_k_proj_norm:11.691861`
- `step:1500/2000 train_loss:13.8666 lao_k_proj_norm:33.094238`
- `step:2000/2000 train_loss:14.2215 lao_k_proj_norm:39.803844 step_avg:56.35ms`
- `final_int8_zlib_roundtrip_exact val_bpb:8.42629626`

True GQA custom-op, scaled only (`lao_customop_compile_gqa_scaled_20260417ae`):

- `step:500/2000 train_loss:3.9592 lao_k_proj_norm:4.497251 step_avg:104.21ms`
- `step:1000/2000 train_loss:3.9522 lao_k_proj_norm:21.312128 step_avg:74.66ms`
- `step:1500/2000 train_loss:4.0606 lao_k_proj_norm:32.045517 step_avg:64.85ms`
- `step:2000/2000 train_loss:3.7509 lao_k_proj_norm:38.961025 step_avg:61.22ms`
- `final_int8_zlib_roundtrip_exact val_bpb:2.33754929`

Explicit, scaled only (`lao_explicit_compile_scaled_20260417af`):

- `step:500/2000 train_loss:4.3383 lao_k_proj_norm:4.009159 step_avg:95.13ms`
- `step:1000/2000 train_loss:4.2993 lao_k_proj_norm:4.009159`
- `step:1500/2000 train_loss:4.1536 lao_k_proj_norm:4.009159`
- `step:2000/2000 train_loss:4.0433 lao_k_proj_norm:4.009159 step_avg:55.71ms`
- `final_int8_zlib_roundtrip_exact val_bpb:2.51452324`

Interpretation:

- fixed temperature repaired the catastrophic long-run failure mode
- the GQA fallback path is not the main culprit; the head-matched control still diverges badly
- scaled-only exact-v1 is now trainable at `2000` steps, but still leaves quality on the table

## 22. GPT-Pro-guided stabilization: LAO-only softcap

Custom-op, scaled + `LAO_BIAS_SOFTCAP=4` (`lao_customop_compile_gqa_scaled_softcap4_20260417ag`):

- `step:500/2000 train_loss:3.9362 lao_k_proj_norm:5.726208 step_avg:49.58ms`
- `step:1000/2000 train_loss:3.7803 lao_k_proj_norm:6.089944 step_avg:52.06ms`
- `step:1500/2000 train_loss:3.6782 lao_k_proj_norm:15.388528 step_avg:51.88ms`
- `step:2000/2000 train_loss:3.4541 lao_k_proj_norm:24.312984 step_avg:51.45ms`
- `final_int8_zlib_roundtrip_exact val_bpb:2.18461973`

Explicit, scaled + `LAO_BIAS_SOFTCAP=4` (`lao_explicit_compile_scaled_softcap4_20260417ah`):

- `step:500/2000 train_loss:3.9539 lao_k_proj_norm:5.815899 step_avg:46.89ms`
- `step:1000/2000 train_loss:3.7746 lao_k_proj_norm:6.961874 step_avg:46.12ms`
- `step:1500/2000 train_loss:3.6855 lao_k_proj_norm:14.740128 step_avg:45.70ms`
- `step:2000/2000 train_loss:3.4843 lao_k_proj_norm:24.593014 step_avg:45.50ms`
- `final_int8_zlib_roundtrip_exact val_bpb:2.18279377`

Interpretation:

- LAO-only softcap is the key second stabilization knob on this stack
- it sharply improves capped val bpb relative to scaled-only runs
- once stabilized, the explicit path is slightly faster than the custom-op path and reaches essentially identical quality

## 23. Narrow follow-up sweeps inside the stabilized explicit lane

Lower temperature (`LAO_SCORE_ALPHA=0.5`, `LAO_BIAS_SOFTCAP=4`) (`lao_explicit_compile_alpha05_softcap4_20260417aj`):

- `step_avg:43.00ms`
- `final_int8_zlib_roundtrip_exact val_bpb:2.18662316`
- `final_lao_k_proj_norm:7.39602804`

Smaller latent (`LAO_D_LAO=64`, `LAO_SCORE_ALPHA=1.0`, `LAO_BIAS_SOFTCAP=4`) (`lao_explicit_compile_dlao64_softcap4_20260417ak`):

- `model_params:606480`
- `step_avg:59.05ms`
- `final_int8_zlib_roundtrip_exact val_bpb:2.18221975`
- `final_lao_k_proj_norm:29.68125916`

Interpretation:

- lowering `score_alpha` mainly clamps `k_proj` norm; it does not improve val bpb here
- shrinking `d_lao` to `64` is slightly more parameter-efficient and very slightly better in val bpb than `d_lao=128`, but still not better than baseline

## 24. Matched baseline control on the same moderate `2000`-step lane

Baseline (`baseline_compile_moderate_2000_20260417ai`):

- `model_params:592144`
- `step:500/2000 train_loss:3.9330 step_avg:34.18ms`
- `step:1000/2000 train_loss:3.7609 step_avg:33.35ms`
- `step:1000/2000 val_bpb:2.2361`
- `step:1500/2000 train_loss:3.6421`
- `step:2000/2000 train_loss:3.4684 step_avg:33.10ms`
- `final_int8_zlib_roundtrip_exact val_bpb:2.16919295`

Interpretation:

- the best bounded exact-v1 result so far does not beat the matched baseline on this use-case
- best LAO result in this batch:
  - `lao_explicit_compile_dlao64_softcap4_20260417ak`
  - `val_bpb:2.18221975`
- matched baseline:
  - `baseline_compile_moderate_2000_20260417ai`
  - `val_bpb:2.16919295`
- stabilization solved the trainability problem, but not the modeling usefulness problem

## 25. Final bounded exact-v1 sweep recommended by GPT Pro

Same moderate compiled lane, keeping the stabilized explicit path, but testing finer chunk granularity:

- `NUM_LAYERS=4`
- `MODEL_DIM=128`
- `NUM_HEADS=4`
- `NUM_KV_HEADS=2`
- `TRAIN_SEQ_LEN=128`
- `TRAIN_BATCH_TOKENS=8192`
- `LAO_D_KQ=8`
- `LAO_D_LAO=128`
- `LAO_SCORE_ALPHA=1.0`

Chunk size `16`, softcap `4` (`lao_explicit_compile_chunk16_softcap4_20260417al`):

- `step_avg:43.68ms`
- `final_int8_zlib_roundtrip_exact val_bpb:2.19267559`
- `final_lao_k_proj_norm:17.72470093`

Chunk size `16`, softcap `6` (`lao_explicit_compile_chunk16_softcap6_20260417am`):

- `step_avg:40.68ms`
- `final_int8_zlib_roundtrip_exact val_bpb:2.18870665`
- `final_lao_k_proj_norm:6.56893921`

Interpretation:

- neither finer-granularity exact-v1 sweep beat the earlier stabilized chunk-32 runs
- neither run beat the matched baseline
- the softcap-6 variant reduced norm growth further, but still did not recover a quality win
- because neither candidate beat baseline, the recommended replicate slot is not worth spending on exact-v1 for this use-case

## Updated read after stabilization

- exact-v1 is now technically viable on this stack:
  - no catastrophic long-run divergence in the stabilized explicit lane
  - moderate compiled throughput is now in a plausible range (`45.50ms` vs `33.10ms`, about `0.727x` baseline)
- the best current execution path is no longer the custom-op lane; it is the stabilized explicit path
- the remaining blocker is not execution but value:
  - exact-v1 has not yet shown a win over the matched baseline on this moderate Spark canary
- after the final bounded sweep, exact-v1 should be treated as negative-to-inconclusive for this use-case rather than an open tuning lane
