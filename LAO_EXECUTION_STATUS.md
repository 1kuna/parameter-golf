# LAO Execution Status

## Current lane

- Active branch: `codex/lao-prototype`
- Archive snapshot commit: `08891fd`
- Archive refs:
  - `archive/main-20260415`
  - `archive-main-20260415`

## Completed locally

- Archived the prior leaderboard-search state and reset onto a clean baseline branch.
- Added a shared LAO implementation under `src/lao/`:
  - typed config
  - factored `AttentionPrior`
  - per-token Q / per-chunk K module
  - explicit chunk metadata via `chunk_assignment` and `chunk_offsets`
  - causal smoothing with zero-output-at-zero-input behavior
- Integrated LAO into `train_gpt.py` behind env flags:
  - `USE_LAO`
  - `LAO_CHUNK_SIZE`
  - `LAO_D_KQ`
  - `LAO_D_LAO`
  - `LAO_SMOOTHING_STEPS`
  - `LAO_POOLING_TYPE`
- Added local tests for:
  - LAO shapes / zero-init / deterministic output
  - token-level prefix-causality
  - attention equivalence when LAO bias is zero
  - compact-`G` bias reconstruction
  - chunk-score reference forward equivalence
  - chunk-score reference gradient equivalence
  - model equivalence at init
  - int8 + zlib round-trip on the LAO model
  - integrated gradient warmup behavior in this backbone
  - MLX zero-init equivalence for the local Apple Silicon path
- Added a reusable local comparison harness:
  - `compare_lao_reference_impls.py`
  - compares explicit dense-bias attention against the compact-`G` reference path and the custom-op reference path
  - reports forward/gradient max error and average runtime
- Added a Python custom-op scaffold under `src/lao/custom_op.py`:
  - exact `lao_attention_exact(...)` operator boundary over `Q,K,V,G,chunk_assignment,chunk_offsets`
  - `register_fake(...)` support for compile/fake tensor flows
  - `register_autograd(...)` support so the op is training-safe
  - env-gated dispatch through `LAO_USE_CUSTOM_OP=1`
- Added a compiled-extension lane under `src/lao/cpp_extension.py` and `src/lao/csrc/`:
  - CPU C++ extension that matches the exact reference locally
  - naive CUDA forward extension that builds and matches the exact reference on Spark
  - env-gated dispatch through `LAO_USE_CPP_EXTENSION=1`
- Reworked the compact-`G` exact reference into an online streaming formulation:
  - exact chunk-by-chunk softmax accumulation
  - no stacked chunk-output/logit tensor assembly
  - closer to the future flash-style kernel shape
- Verification run completed:
  - `./.venv/bin/python -m pytest -q tests/unit/test_lao_module.py tests/unit/test_lao_causality.py tests/unit/test_attention.py tests/unit/test_model.py`
  - `./.venv/bin/python -m mypy src/lao`
- Local Apple Silicon probes completed:
  - tiny MLX compute-only benchmark
  - tiny MLX fixed-batch active-vs-frozen ablation
  - results recorded in `LOCAL_MLX_BENCHMARKS.md`
- First Spark canaries completed:
  - containerized baseline smoke
  - containerized LAO smoke
  - containerized frozen-`k_proj` LAO smoke
  - results recorded in `SPARK_CANARY_RESULTS_20260416.md`
- Second Spark compile pass completed:
  - compile-safe smoothing rewrite
  - compile-safe chunk pooling rewrite
  - containerized compiled LAO smoke
  - containerized compiled frozen-`k_proj` LAO smoke
  - tiny Spark eager-vs-compiled equivalence probe
  - results recorded in `SPARK_CANARY_RESULTS_20260416.md`

## Key findings for this repo

1. PyTorch SDPA `attn_mask` does not backprop the additive LAO bias in the way we need, so the LAO-enabled path currently uses explicit logits/softmax when `prior is not None`.
2. This baseline already zero-inits each attention output projection, so LAO gradients do not start immediately:
   - backward 1: LAO sees no gradient
   - after attention projection wakes up: LAO `K_proj` gets gradient
   - after `K_proj` wakes up: the rest of LAO gets gradient
3. The MLX local path now mirrors the opt-in LAO lane closely enough for small Apple Silicon sanity checks, including `LAO_FREEZE_K_PROJ` and `lao_k_proj_norm` logging.
4. On Spark, the host Python stacks were CPU-only; the working GPU path is the preloaded NVIDIA PyTorch container plus repo-local `.container_deps` for `sentencepiece`.
5. `VAL_TOKEN_LIMIT` now exists in both trainers so Spark canaries can validate on a bounded token window instead of the full fixed val split.
6. The original Spark blocker was compile instability in the LAO path; that blocker is now cleared for the current implementation.
7. Current Spark throughput result: active compiled LAO improved from about `3402.67 ms/step` to about `1215.22 ms/step`, but the ratio vs compiled baseline is still only about `0.309`, which remains below the viability bar.
8. The earlier compiled-quality alarm was confounded by the trainer's wallclock-based warmdown schedule; slower compiled runs got smaller learning rates during the short canary.
9. After rerunning fair canaries with `MAX_WALLCLOCK_SECONDS=0` and `WARMDOWN_ITERS=0`, eager and compiled active LAO are in the same range, but the active-vs-frozen delta is tiny and inconsistent:
   - eager no-wallclock: active slightly better than frozen
   - compiled no-wallclock: active slightly worse than frozen
10. A tiny eager-vs-compiled fixed-batch training harness stays close over multiple update steps, which argues against a gross compile-only learning failure.
11. An experimental `LAO_USE_FLEX_ATTENTION=1` fused-attention attempt was carried through implementation and Spark canaries, but the current NVIDIA PyTorch 25.11 stack fails in flex-attention backward compilation with a Triton fp32/bf16 dtype mismatch. The path is left opt-in only and disabled by default.
12. A bounded follow-up probe on the advertised FlexAttention `kernel_options={"BACKEND": "FLASH"}` path also fails on the current Spark container, including on a tiny toy score-mod example, with `NameError('FLASH is not defined')` during codegen. That makes the stock FLASH backend unavailable in practice on the current stack.
13. The LAO math is now also refactored around compact chunk scores `G=[B,H,T,C]` in `src/lao/attention.py`, and there is an exact chunk-decomposition oracle that matches the explicit dense-bias path in both forward output and gradients locally.
14. There is now a real opaque PyTorch custom-op boundary for exact v1 (`lao_attention_exact(...)`), and it passes local forward/gradient equivalence tests plus `torch.library.opcheck(...)`. That means later kernel work can swap implementation under a stable operator surface instead of re-plumbing the model.
15. The compact-`G` reference path now uses an exact streaming online-softmax formulation, which is materially closer to a flash-style kernel than the earlier stack-and-mix oracle.
16. The custom-op path also passes a local `torch.compile(fullgraph=True)` smoke on CPU, so the opaque operator boundary is working as intended in compile flows before any CUDA kernel lands.
17. `AttentionPrior` now carries explicit `chunk_offsets` in addition to `chunk_assignment`, so the exact reference and custom-op path can slice `K,V` by chunk directly instead of reconstructing chunk spans indirectly.
18. A compiled CPU extension now builds locally and matches the explicit reference (`forward_max_abs ~= 1.79e-7`), which proves the custom-op surface can swap to native code without changing model wiring.
19. A naive CUDA forward extension now builds inside the Spark NVIDIA container and matches the exact reference on a tiny smoke (`forward_max_abs ~= 2.38e-7`).
20. The real custom-op path with `LAO_USE_CUSTOM_OP=1` and `LAO_USE_CPP_EXTENSION=1` also matches on Spark tiny CUDA comparisons, including gradients through the custom-op wrapper, but it is still a correctness prototype rather than a throughput candidate.
21. A warp-specialized CUDA forward kernel for `head_dim <= 32` plus trainer-side extension prewarm materially changed the picture on Spark:
   - tiny eager custom-op 10-step canary: `134.69 ms/step`, `val_bpb:3.56282595`
   - matched tiny eager explicit canary: `112.75 ms/step`, `val_bpb:3.56309294`
   - so eager exact-v1 custom-op is now about `0.837x` the eager explicit reference on the real trainer path, not the earlier `0.309x` compiled-vs-baseline failure mode.
22. The custom-op CUDA backward is now hybrid:
   - head-matched path uses a direct manual backward
   - true GQA path falls back to explicit dense-bias autograd because that is faster and more stable than the hand-written grouped backward on this stack
23. `torch.compile` is now practical with the opaque custom-op boundary:
   - tiny compiled 50-step explicit canary: `398.36 ms/step`, `val_bpb:3.08927586`
   - tiny compiled 50-step custom-op canary: `382.67 ms/step`, `val_bpb:3.08734686`
   - on that tiny capped lane, compiled custom-op is slightly faster overall and slightly better in short-horizon val bpb.
24. A moderate compiled canary (`4 layers`, `model_dim=128`, `seq_len=128`, `train_batch_tokens=8192`) is also functional:
   - 200-step explicit compiled canary: `167.38 ms/step`, `val_bpb:2.63607528`
   - 200-step custom-op compiled canary: `194.04 ms/step`, `val_bpb:2.48519073`
   - so the custom-op lane remains slower there, but it is still within the same order of magnitude and does train meaningfully.
25. The next blocker is no longer "can we make exact v1 compile or run fast at all"; it is long-run stability under compiled moderate runs:
   - explicit compiled moderate `2000`-step canary goes `NaN` by step `500`
   - custom-op compiled moderate `2000`-step canary stays finite through `2000`, but diverges badly (`val_bpb:8.28347703`, `lao_k_proj_norm:40.42127228`)
   - this means the exact-v1 custom-op lane is now materially better than compiled explicit on stability, but not yet stable enough for a longer real run at that moderate shape.
26. The Spark compile environment for nontrivial Triton/Inductor paths was also missing Python development headers by default. Setting:
   - `C_INCLUDE_PATH=/home/kuna/miniconda3/envs/verso/include/python3.12`
   - `CPLUS_INCLUDE_PATH=/home/kuna/miniconda3/envs/verso/include/python3.12`
   clears that blocker for the current compiled probe lane.
27. After exact-v1 LAO and single-slot CCM stalled, I evaluated two nearby completed-chunk-memory variants on a matched short compiled probe (`50` steps, `VAL_TOKEN_LIMIT=8192`, `6 layers`, `model_dim=256`, `seq_len=128`, `train_batch_tokens=8192`):
   - baseline compiled probe: `val_bpb:2.64415552`, `step_avg:41.34ms`
   - CAM integrated memory attention, `chunk32 slots1`: `val_bpb:2.65039314`, `step_avg:54.44ms`
   - CAM integrated memory attention, `chunk32 slots2`: `val_bpb:2.65767310`, `step_avg:56.70ms`
   - CAM with `score_alpha=0.5` did not help materially: `val_bpb:2.64902349`, `step_avg:54.14ms`
   - single-slot CCM with learned slot-attention pooling: `val_bpb:2.64707862`, `step_avg:74.07ms`
   - two-slot CCM with learned slot-attention pooling: `val_bpb:2.65413648`, `step_avg:71.28ms`
   - current read: those follow-up variants are technically healthy but none beat the matched baseline on the compiled short probe.
28. I then tested two recurrent completed-chunk follow-ups on the same matched compiled short probe:
   - CRM: completed chunks are folded into a recurrent chunk-state sequence, and tokens attend over prior recurrent states
   - CRS: completed chunks are folded into a recurrent chunk-state sequence, and each token gets the previous completed recurrent state as a zero-init residual context without extra memory-attention softmax
29. CRM and CRS are both compile-healthy after small compile-friendliness fixes, but both still lose the matched compiled short probe:
   - CRM `chunk32 d64`: `val_bpb:2.66115912`, `step_avg:73.94ms`
   - CRS `chunk32`: `val_bpb:2.65034999`, `step_avg:71.36ms`
   - current read: the broader completed-chunk memory family is technically viable on this stack, but every nearby variant tried so far is slower than baseline and slightly worse on the short compiled probe.

## Next manual gates

### Gate A: baseline remote smoke

Run a short baseline smoke on Spark / H100 first:

```bash
RUN_ID=lao_baseline_smoke \
ITERATIONS=10 \
WARMUP_STEPS=0 \
VAL_LOSS_EVERY=0 \
TRAIN_BATCH_TOKENS=65536 \
torchrun --standalone --nproc_per_node=1 train_gpt.py
```

### Gate B: LAO remote smoke

Then run the matched LAO smoke:

```bash
RUN_ID=lao_smoke \
USE_LAO=1 \
LAO_CHUNK_SIZE=64 \
LAO_D_KQ=16 \
LAO_D_LAO=128 \
LAO_SMOOTHING_STEPS=1 \
ITERATIONS=10 \
WARMUP_STEPS=0 \
VAL_LOSS_EVERY=0 \
TRAIN_BATCH_TOKENS=65536 \
torchrun --standalone --nproc_per_node=1 train_gpt.py
```

### Gate C: throughput probe

Compare tokens/sec or step time between the two runs before any longer training. Because the LAO path currently uses explicit logits/softmax, the throughput ratio is the first real viability gate for this implementation.

Status:

- original compiled-explicit gate failed on 2026-04-16
- later custom-op/native-kernel work materially changed the result
- tiny eager capped canaries now put exact-v1 custom-op at about `0.837x` eager explicit (`134.69 ms/step` vs `112.75 ms/step`)
- tiny compiled capped canaries now put exact-v1 custom-op slightly ahead overall (`382.67 ms/step` vs `398.36 ms/step`) because compile amortizes well behind the opaque op boundary
- moderate compiled capped canaries still show a throughput gap (`194.04 ms/step` custom-op vs `167.38 ms/step` explicit over 200 steps)
- this gate is now partially cleared for tiny compiled canaries, but not cleanly cleared for the moderate lane yet
- see `SPARK_CANARY_RESULTS_20260416.md`

### Gate D: short sign-check training

If throughput is acceptable, run a 5-minute reduced-scale LAO vs frozen-LAO ablation and check:

- loss decreases materially
- `K_proj` norm grows away from zero
- LAO-enabled loss is no worse than frozen-LAO

Status:

- tiny capped Spark sign-check completed
- fair reruns must use `MAX_WALLCLOCK_SECONDS=0` and `WARMDOWN_ITERS=0`
- under that fair short-canary setup, active-vs-frozen deltas were initially too small and inconsistent to call positive
- later exact-v1 custom-op canaries changed the picture:
  - tiny compiled 50-step custom-op is slightly better than tiny compiled explicit in capped val bpb
  - moderate compiled 200-step custom-op reaches better capped val bpb than moderate compiled explicit
- however, longer compiled moderate runs are still unstable:
  - compiled explicit hits `NaN`
  - compiled custom-op stays finite but blows up badly by step `2000`
- the experimental fused flex-attention path does not clear this gate on the current stack because backward compilation fails before training
- the advertised FlexAttention FLASH backend also fails on the current Spark stack before it becomes a viable follow-up
- next real gate is stability, not raw short-horizon sign

### Gate E: exact compact-G correctness harness

Local exactness work needed before custom-kernel work:

- prove that compact chunk scores `G=[B,H,T,C]` reconstruct the dense LAO bias exactly
- prove that the chunk-decomposition oracle matches the explicit LAO path in forward output
- prove that the same oracle matches the explicit path in gradients with respect to `q`, `k`, `v`, `q_lao`, and `k_lao`

Status:

- completed locally on 2026-04-16
- covered by `tests/unit/test_attention.py` and `tests/unit/test_lao_causality.py`
- this is now the correctness harness for future custom-operator work

### Gate F: custom-op scaffold correctness

Local operator work needed before a real kernel lands:

- define a compile-opaque exact-v1 operator boundary over `Q,K,V,G,chunk_assignment,chunk_offsets`
- ensure that operator matches the explicit dense-bias path in forward output
- ensure that operator matches the reference path in gradients
- ensure the operator metadata/autograd registration is valid via `torch.library.opcheck(...)`
- ensure the operator survives a local `torch.compile(fullgraph=True)` smoke without graph-break regressions

Status:

- completed locally on 2026-04-16
- implemented in `src/lao/custom_op.py`
- dispatch is opt-in via `LAO_USE_CUSTOM_OP=1`
- covered by `tests/unit/test_attention.py`

### Gate G: compiled-extension proof

Local/native-code work needed before real CUDA optimization:

- prove the exact-v1 operator surface can swap from Python to compiled native code without changing semantics
- prove a CUDA build is viable on Spark under the current container/toolchain
- prove the custom-op wrapper can call that compiled path and still match the explicit reference on tiny inputs

Status:

- completed for CPU locally on 2026-04-16 via `exercise_lao_cpp_extension.py`
- completed for tiny CUDA forward on Spark on 2026-04-16 via `exercise_lao_cuda_extension.py`
- completed for tiny CUDA custom-op wrapper comparison on Spark via `compare_lao_reference_impls.py`
- now also a performance result:
  - warp-specialized forward kernel materially reduced tiny CUDA custom-op forward time
  - trainer-side prewarm removed extension-load cost from 1-step canaries
  - hybrid CUDA backward policy materially improved end-to-end tiny and moderate compile canaries
- remaining blocker is long-run compiled stability, not whether the extension path can run or train at all

## 2026-04-17 stabilization update

The narrow GPT-Pro-guided stabilization pass materially changed the picture.

What landed locally:

- added fixed LAO score temperature `alpha * dot / sqrt(d_lao)` through `LAO_SCORE_ALPHA`
- added LAO-only bias softcap through `LAO_BIAS_SOFTCAP`
- mirrored those knobs in the MLX path
- added regression coverage for the new factored-prior contract and LAO-only softcap

Local verification:

- `./.venv/bin/python -m py_compile train_gpt.py train_gpt_mlx.py src/lao/*.py tests/unit/*.py`
- `./.venv/bin/python -m pytest -q tests/unit/test_lao_module.py tests/unit/test_attention.py tests/unit/test_model.py tests/unit/test_train_gpt_mlx_lao.py`
- result: `23 passed`

Spark follow-up canaries on the moderate compiled config (`4 layers`, `dim=128`, `seq=128`, `batch_tokens=8192`, `kv_heads=2`):

- head-matched custom-op, scaled only:
  - `lao_customop_compile_headmatched_20260416ad`
  - still diverges badly by `2000`
  - `val_bpb:8.42629626`
  - `final_lao_k_proj_norm:39.803844`
- true GQA custom-op, scaled only:
  - `lao_customop_compile_gqa_scaled_20260417ae`
  - stable through `2000`
  - `step_avg:61.22ms`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.33754929`
  - `final_lao_k_proj_norm:38.961025`
- explicit, scaled only:
  - `lao_explicit_compile_scaled_20260417af`
  - stable through `2000`
  - `step_avg:55.71ms`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.51452324`
  - `final_lao_k_proj_norm:4.009159`
- custom-op, scaled + `LAO_BIAS_SOFTCAP=4`:
  - `lao_customop_compile_gqa_scaled_softcap4_20260417ag`
  - `step_avg:51.45ms`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.18461973`
  - `final_lao_k_proj_norm:24.31298447`
- explicit, scaled + `LAO_BIAS_SOFTCAP=4`:
  - `lao_explicit_compile_scaled_softcap4_20260417ah`
  - `step_avg:45.50ms`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.18279377`
  - `final_lao_k_proj_norm:24.59301376`
- explicit, scaled + `LAO_BIAS_SOFTCAP=4`, `LAO_SCORE_ALPHA=0.5`:
  - `lao_explicit_compile_alpha05_softcap4_20260417aj`
  - `step_avg:43.00ms`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.18662316`
  - `final_lao_k_proj_norm:7.39602804`
- explicit, scaled + `LAO_BIAS_SOFTCAP=4`, `LAO_D_LAO=64`:
  - `lao_explicit_compile_dlao64_softcap4_20260417ak`
  - `model_params:606480`
  - `step_avg:59.05ms`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.18221975`
  - `final_lao_k_proj_norm:29.68125916`
- baseline control:
  - `baseline_compile_moderate_2000_20260417ai`
  - `model_params:592144`
  - `step_avg:33.10ms`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.16919295`

Current read:

- the primary instability issue was LAO logit scale; fixed temperature plus LAO-only softcap repaired the catastrophic long-run failures
- the GQA backward fallback is not the main problem; the head-matched control still diverges under scaled-only settings
- after stabilization, the explicit path is now the preferred execution lane on this stack:
  - it is faster than the custom-op lane on the same stabilized config
  - it reaches essentially the same capped val bpb
- best bounded exact-v1 result so far is still slightly worse than the matched baseline on this use-case:
  - best LAO so far: `2.18221975` (`LAO_D_LAO=64`, explicit, scaled + softcap)
  - matched baseline: `2.16919295`
- throughput is no longer the blocker for the stabilized explicit path on this moderate lane:
  - `33.10ms` baseline vs `45.50ms` stabilized explicit (`~0.727x`)
- the current blocker is model usefulness, not raw executability:
  - exact-v1 is now trainable and reasonably fast
  - but it has not yet beaten the baseline on this moderate Spark canary

## 2026-04-17 final bounded exact-v1 sweep

After the stabilization pass, the remaining GPT-Pro-guided question was whether one last structural sweep could close the small gap to baseline without reopening systems work.

Final two canaries on the same moderate compiled lane:

- explicit, `LAO_CHUNK_SIZE=16`, `LAO_BIAS_SOFTCAP=4`:
  - `lao_explicit_compile_chunk16_softcap4_20260417al`
  - `step_avg:43.68ms`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.19267559`
  - `final_lao_k_proj_norm:17.72470093`
- explicit, `LAO_CHUNK_SIZE=16`, `LAO_BIAS_SOFTCAP=6`:
  - `lao_explicit_compile_chunk16_softcap6_20260417am`
  - `step_avg:40.68ms`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.18870665`
  - `final_lao_k_proj_norm:6.56893921`

Comparison to the best earlier exact-v1 result:

- best earlier exact-v1:
  - `lao_explicit_compile_dlao64_softcap4_20260417ak`
  - `val_bpb:2.18221975`
- matched baseline:
  - `baseline_compile_moderate_2000_20260417ai`
  - `val_bpb:2.16919295`

Final call for this repo/use-case:

- exact-v1 is no longer blocked on stability or implementation feasibility
- exact-v1 also no longer needs more backend/kernel work for evaluation on this lane
- after the final bounded sweep, exact-v1 still does not beat the matched baseline
- treat exact-v1 as **negative-to-inconclusive for this use-case**
- if work continues, the next step should be a nearby architecture pivot, not more exact-v1 knob turning

## 2026-04-17 completed-chunk memory pivot

Pivot implemented:

- shared completed-chunk memory branch
- one memory K/V token per fully completed chunk
- per-token query attends only to prior chunk memories
- zero-init output projection preserves vanilla equivalence at init

Implementation pointers:

- `src/chunk_memory.py`
- `train_gpt.py`
- `tests/unit/test_chunk_memory.py`
- `CCM_PIVOT_RESULTS_20260417.md`

Current pivot outcome:

- best selected config so far:
  - `USE_CCM=1`
  - `CCM_CHUNK_SIZE=32`
  - `CCM_D_MEM=32`
- three-seed matched average on the moderate compiled `2000`-step lane:
  - baseline: `2.16800422`
  - pivot: `2.16818621`
  - delta: `+0.00018199` bpb for the pivot

Read:

- this pivot is much closer to baseline than exact-v1 LAO
- it is viable enough to justify being considered a serious lane
- but it is not yet proven better than baseline
- this is now a modeling decision boundary rather than an engineering blocker

## 2026-04-17 follow-up after GPT-Pro guidance

Bounded single-slot CCM capacity sweep:

- `CCM_CHUNK_SIZE=32`, `CCM_D_MEM=64`
  - seed `1337`: `val_bpb:2.16388017` vs baseline `2.16919295`
  - fresh matched seed `1340`: `val_bpb:2.17467362` vs baseline `2.17132917`

Interpretation:

- stronger ceiling than the earlier `D_MEM=32` lane
- but no clear replicated win yet

Nearest architecture pivot attempted next:

- multi-slot completed-chunk memory via `CCM_NUM_SLOTS`
- local wiring/tests landed cleanly
- first bounded `200`-step selectors at `CCM_CHUNK_SIZE=32`, `CCM_D_MEM=64` were poor:
  - `CCM_NUM_SLOTS=2`: `val_bpb:2.47546538`
  - `CCM_NUM_SLOTS=4`: `val_bpb:2.48893652`

Current read:

- best current lane remains single-slot CCM, not multi-slot
- single-slot CCM with more width is promising but still not a clear promoted winner
- next move now needs a fresh judgment call, not more blind local tuning

## 2026-04-17 autonomous follow-up after the anti-escalation correction

I stopped escalating and resolved the next question directly with more matched runs.

Additional matched baseline vs single-slot CCM runs:

- baseline seed `1341`:
  - `baseline_compile_moderate_2000_seed1341_20260417be`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.16944768`
- single-slot CCM `chunk32/d64` seed `1341`:
  - `ccm_compile_moderate_2000_chunk32_d64_seed1341_20260417bf`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.17515700`

This makes the `chunk32/d64` three-seed average:

- baseline: `2.16998993`
- pivot: `2.17123693`

So:

- the stronger `D_MEM=64` single-slot lane does not replicate cleanly enough to promote
- the first multi-slot selectors also look weak
- current best conclusion is:
  - completed-chunk memory is the most promising non-LAO pivot tried so far
  - but neither single-slot nor first-pass multi-slot has produced a clear replicated win over baseline

## 2026-04-17 follow-up: chunk-conditioned MLP modulation (CMOD)

I tried a cheaper state-injection path that uses completed chunks to modulate the MLP input instead of adding another memory attention branch.

Mechanism:

- mean-pool completed chunks into chunk summaries
- run a recurrent chunk-state update across completed chunks
- gather the previous completed chunk state for each token
- map that state to `(scale, shift)` and modulate the MLP input as `x * (1 + scale) + shift`
- preserve vanilla equivalence at init with a zero-initialized modulation projection

Implementation:

- `src/chunk_modulation.py`
- `train_gpt.py`
- local coverage:
  - `tests/unit/test_chunk_modulation.py`
  - `tests/unit/test_model.py`

Shared compiled probe config:

- `NUM_LAYERS=6`
- `MODEL_DIM=256`
- `NUM_HEADS=4`
- `NUM_KV_HEADS=2`
- `MLP_MULT=2`
- `TRAIN_SEQ_LEN=128`
- `TRAIN_BATCH_TOKENS=8192`
- `ENABLE_TORCH_COMPILE=1`
- `MAX_WALLCLOCK_SECONDS=0`

Baseline matched `2000`-step references:

- seed `1337`
  - `baseline_compile_cmodprobe_2000_20260417e`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.05452102`
  - `step_avg:41.96ms`
- seed `1338`
  - `baseline_compile_cmodprobe_2000_seed1338_20260417g`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.05137990`
  - `step_avg:42.94ms`
- seed `1339`
  - `baseline_compile_cmodprobe_2000_seed1339_20260417m`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.05330882`
  - `step_avg:45.29ms`

Full CMOD (`CMOD_RECURRENCE_TYPE=gru`) results:

- short selector
  - `cmod_compile_selector_chunk32_20260417a`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.63697452`
  - `step_avg:82.47ms`
- `200`-step probe
  - `cmod_compile_probe_200_20260417d`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.41490794`
  - `step_avg:69.93ms`
- `2000`-step seed `1337`
  - `cmod_compile_probe_2000_20260417f`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.05099678`
  - `step_avg:68.12ms`
- `2000`-step seed `1338`
  - `cmod_compile_probe_2000_seed1338_20260417h`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.05089594`
  - `step_avg:70.13ms`
- `2000`-step seed `1339`
  - `cmod_compile_probe_2000_seed1339_20260417n`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.04462280`
  - `step_avg:69.74ms`

Three-seed summary for full CMOD:

- baseline average:
  - `2.05306991` bpb
- full CMOD average:
  - `2.04883851` bpb
- delta:
  - `-0.00423140` bpb for full CMOD

Cheaper CMOD recurrence follow-up:

- added `CMOD_RECURRENCE_TYPE=input_only`, which removes the recurrent state-to-state projections but keeps the same completed-chunk causal contract and zero-init modulation head
- local tests stayed green

Results for `CMOD_RECURRENCE_TYPE=input_only`:

- short selector
  - `cmod_compile_selector_chunk32_inputonly_20260417i`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.63192662`
  - `step_avg:68.81ms`
- `200`-step probe
  - `cmod_compile_probe_200_inputonly_20260417j`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.41866003`
  - `step_avg:55.60ms`
- `2000`-step seed `1337`
  - `cmod_compile_probe_2000_inputonly_20260417k`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.05046559`
  - `step_avg:59.17ms`
- `2000`-step seed `1338`
  - `cmod_compile_probe_2000_inputonly_seed1338_20260417l`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.05937308`
  - `step_avg:60.94ms`

Read:

- full CMOD is the first post-LAO memory-like branch with a credible replicated positive Spark screen
- the cheaper `input_only` recurrence looked promising on one seed but did not replicate, so it is parked
- Spark remains a screening lane only; the next real gate for full CMOD is confirmation on the official `8xH100` lane

Suggested `8xH100` confirmation order:

1. matched baseline canary with the same small compiled config used above
2. matched full-CMOD canary:
   - `USE_CMOD=1`
   - `CMOD_CHUNK_SIZE=32`
   - `CMOD_RECURRENCE_TYPE=gru`
3. if the sign still holds, run the proper `8xH100` wallclock-limited training config and compare official score plus throughput

## 2026-04-17 H100 confirmation result

RunPod / H100 infrastructure:

- important setup lesson: use direct public-IP SSH with exposed TCP for normal file transfer (`rsync`/`scp`), not the `ssh.runpod.io` proxy path
- `1xH100` preflight passed
- `8xH100` preflight passed

`8xH100` preflight metrics:

- baseline `1gpu` compile smoke:
  - `final_int8_zlib_roundtrip_exact val_bpb:5.76284026`
  - `step_avg:102.06ms`
- baseline `8gpu` compile smoke:
  - `final_int8_zlib_roundtrip_exact val_bpb:5.76144372`
  - `step_avg:5740.70ms`
- `CMOD` `8gpu` compile smoke:
  - `final_int8_zlib_roundtrip_exact val_bpb:5.72825160`
  - `step_avg:11372.67ms`
  - `Total submission size int8+zlib: 3268318`

Read from preflight:

- the real H100 lane is healthy
- `CMOD` compiles and trains under DDP on the official hardware
- even the tiny H100 screen already shows roughly a `1.98x` step-time penalty for `CMOD`

Official wallclock-limited `8xH100` run:

- config:
  - default repo official shape from `train_gpt.py` / `README.md`
  - `USE_CMOD=1`
  - `CMOD_CHUNK_SIZE=32`
  - `CMOD_RECURRENCE_TYPE=gru`
  - default `MAX_WALLCLOCK_SECONDS=600`
- observed:
  - `step:1000/20000 val_bpb:1.9703`
  - `step:2000/20000 val_bpb:3.6064`
  - `step:2600/20000 train_loss:4.9338 ... cmod_proj_norm:169.395844`
- decision:
  - manually stopped after the instability was obvious
  - `CMOD` does not promote to the official 10-minute lane
  - park this branch for H100 spend
