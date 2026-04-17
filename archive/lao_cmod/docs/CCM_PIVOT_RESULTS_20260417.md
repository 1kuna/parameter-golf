# Completed-Chunk Memory Pivot Results (2026-04-17)

## Architecture

Pivot branch: a shared completed-chunk memory module added alongside the normal block path.

- each fully completed chunk emits one memory K/V token
- each token forms a query against prior chunk memories only
- current chunk and future chunks are masked out exactly
- the branch output is added through a zero-initialized output projection

Implementation:

- module: `src/chunk_memory.py`
- trainer/model wiring: `train_gpt.py`
- local regression coverage:
  - `tests/unit/test_chunk_memory.py`
  - `tests/unit/test_model.py`

## Local verification

Passed:

- `./.venv/bin/python -m py_compile train_gpt.py src/chunk_memory.py tests/unit/test_chunk_memory.py tests/unit/test_model.py`
- `./.venv/bin/python -m pytest -q tests/unit/test_chunk_memory.py tests/unit/test_model.py`
- `./.venv/bin/python -m pytest -q tests/unit/test_lao_module.py tests/unit/test_lao_causality.py tests/unit/test_attention.py tests/unit/test_chunk_memory.py tests/unit/test_model.py tests/unit/test_train_gpt_mlx_lao.py`

The pivot-specific local coverage proves:

- zero-init output is exactly zero
- prefix causality ignores future chunks
- upstream memory projections follow the expected one-step warmup behind the zero-init output projection
- zero-init model logits match the vanilla baseline model exactly

## Spark preflight

Compiled smoke:

- run: `ccm_compile_smoke_20260417an`
- config:
  - `NUM_LAYERS=4`
  - `MODEL_DIM=128`
  - `NUM_HEADS=4`
  - `NUM_KV_HEADS=2`
  - `TRAIN_SEQ_LEN=128`
  - `TRAIN_BATCH_TOKENS=8192`
  - `USE_CCM=1`
  - `CCM_CHUNK_SIZE=16`
  - `CCM_D_MEM=16`
  - `ENABLE_TORCH_COMPILE=1`
  - `ITERATIONS=10`
  - `WARMUP_STEPS=0`
  - `WARMDOWN_ITERS=0`
  - `MAX_WALLCLOCK_SECONDS=0`
- result:
  - `final_int8_zlib_roundtrip_exact val_bpb:3.39774175`
  - `final_ccm_out_proj_norm:2.16109395`

Interpretation:

- config/schema/data path were all valid
- compiled path ran end-to-end
- branch woke up cleanly

## 200-step selection canaries

Shared config:

- `NUM_LAYERS=4`
- `MODEL_DIM=128`
- `NUM_HEADS=4`
- `NUM_KV_HEADS=2`
- `MLP_MULT=2`
- `TRAIN_SEQ_LEN=128`
- `TRAIN_BATCH_TOKENS=8192`
- `VAL_TOKEN_LIMIT=65536`
- `ITERATIONS=200`
- `WARMUP_STEPS=20`
- `WARMDOWN_ITERS=0`
- `MAX_WALLCLOCK_SECONDS=0`
- `ENABLE_TORCH_COMPILE=1`

### Memory width sweep at `CCM_CHUNK_SIZE=16`

- `ccm_compile_canary_d16_20260417ao`
  - `CCM_D_MEM=16`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.48008517`
  - `step_avg:45.06ms`
- `ccm_compile_canary_d32_20260417ap`
  - `CCM_D_MEM=32`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.47900451`
  - `step_avg:41.67ms`

Winner: `CCM_D_MEM=32`

### Chunk-size sweep at `CCM_D_MEM=32`

- `ccm_compile_canary_chunk8_d32_20260417ar`
  - `CCM_CHUNK_SIZE=8`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.48166034`
  - `step_avg:42.32ms`
- `ccm_compile_canary_chunk16_d32_20260417ap`
  - `CCM_CHUNK_SIZE=16`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.47900451`
  - `step_avg:41.67ms`
- `ccm_compile_canary_chunk32_d32_20260417as`
  - `CCM_CHUNK_SIZE=32`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.47688775`
  - `step_avg:42.18ms`

Winner: `CCM_CHUNK_SIZE=32`, `CCM_D_MEM=32`

## 2000-step matched canaries

Shared config:

- `NUM_LAYERS=4`
- `MODEL_DIM=128`
- `NUM_HEADS=4`
- `NUM_KV_HEADS=2`
- `MLP_MULT=2`
- `TRAIN_SEQ_LEN=128`
- `TRAIN_BATCH_TOKENS=8192`
- `VAL_TOKEN_LIMIT=65536`
- `ITERATIONS=2000`
- `WARMUP_STEPS=20`
- `WARMDOWN_ITERS=0`
- `MAX_WALLCLOCK_SECONDS=0`
- `ENABLE_TORCH_COMPILE=1`

### Seed 1337

Baseline:

- run: `baseline_compile_moderate_2000_20260417ai`
- `final_int8_zlib_roundtrip_exact val_bpb:2.16919295`
- `step_avg:33.10ms`

Pivot:

- run: `ccm_compile_moderate_2000_chunk32_d32_20260417at`
- `CCM_CHUNK_SIZE=32`
- `CCM_D_MEM=32`
- `final_int8_zlib_roundtrip_exact val_bpb:2.17022920`
- `step_avg:43.37ms`

Delta vs baseline: `+0.00103625` bpb

### Seed 1338

Baseline:

- run: `baseline_compile_moderate_2000_seed1338_20260417au`
- `final_int8_zlib_roundtrip_exact val_bpb:2.16564846`
- `step_avg:35.30ms`

Pivot:

- run: `ccm_compile_moderate_2000_chunk32_d32_seed1338_20260417av`
- `final_int8_zlib_roundtrip_exact val_bpb:2.16416126`
- `step_avg:42.87ms`

Delta vs baseline: `-0.00148720` bpb

### Seed 1339

Baseline:

- run: `baseline_compile_moderate_2000_seed1339_20260417aw`
- `final_int8_zlib_roundtrip_exact val_bpb:2.16917124`
- `step_avg:49.30ms`

Pivot:

- run: `ccm_compile_moderate_2000_chunk32_d32_seed1339_20260417ax`
- `final_int8_zlib_roundtrip_exact val_bpb:2.17016816`
- `step_avg:42.30ms`

Delta vs baseline: `+0.00099692` bpb

## Three-seed average

Baseline average:

- `(2.16919295 + 2.16564846 + 2.16917124) / 3`
- `2.16800422`

Pivot average:

- `(2.17022920 + 2.16416126 + 2.17016816) / 3`
- `2.16818621`

Average delta:

- `+0.00018199` bpb for the pivot relative to baseline

## Current read

- completed-chunk memory is materially more promising than exact-v1 LAO for this repo/use-case
- the pivot is compile-stable, causal, and close to baseline
- but across three matched seeds it is not a clear winner yet
- the current state is best described as:
  - **near-baseline**
  - **plausibly viable**
  - **not yet proven better**

## Decision boundary

This is now a modeling judgment call, not a systems one:

1. keep doing bounded pivot tuning because the gap is tiny
2. call the pivot tied-to-slightly-worse and stop
3. carry the completed-chunk-memory idea into another nearby formulation

## 2026-04-17 follow-up: memory-width sweep

Prompted by GPT Pro, I ran a bounded capacity sweep at the current best chunking.

Shared config:

- `CCM_CHUNK_SIZE=32`
- `ENABLE_TORCH_COMPILE=1`
- matched moderate `2000`-step lane

### Seed 1337

Baseline:

- `baseline_compile_moderate_2000_20260417ai`
- `val_bpb:2.16919295`

Single-slot CCM, `CCM_D_MEM=64`:

- `ccm_compile_moderate_2000_chunk32_d64_20260417ay`
- `val_bpb:2.16388017`
- `step_avg:41.42ms`

Delta vs baseline:

- pivot better by `0.00531278` bpb

### Fresh matched seed 1340 replicate

Baseline:

- `baseline_compile_moderate_2000_seed1340_20260417ba`
- `val_bpb:2.17132917`

Single-slot CCM, `CCM_D_MEM=64`:

- `ccm_compile_moderate_2000_chunk32_d64_seed1340_20260417bb`
- `val_bpb:2.17467362`
- `step_avg:42.61ms`

Delta vs baseline:

- pivot worse by `0.00334445` bpb

Read:

- `D_MEM=64` clearly improved the ceiling of the single-slot CCM lane
- but the fresh matched-seed replicate did not confirm a stable promoted winner

### Second fresh matched seed 1341

Baseline:

- `baseline_compile_moderate_2000_seed1341_20260417be`
- `2.16944768`

Single-slot CCM, same config:

- `ccm_compile_moderate_2000_chunk32_d64_seed1341_20260417bf`
- `2.17515700`

Delta:

- pivot worse by `0.00570932` bpb

Three-seed average for this `chunk32`, `d_mem64` line:

- baseline:
  - `(2.16919295 + 2.17132917 + 2.16944768) / 3`
  - `2.16998993`
- pivot:
  - `(2.16388017 + 2.17467362 + 2.17515700) / 3`
  - `2.17123693`
- delta:
  - pivot worse by `0.00124700` bpb

Updated read:

- `D_MEM=64` improved the best-case single-slot CCM result
- but after two fresh matched replicates, the line does not hold up as a promoted winner
- treat single-slot CCM `chunk32/d64` as promising but unproven, not promoted

## 2026-04-17 follow-up: multi-slot completed-chunk memory

Nearest architecture pivot after the inconclusive single-slot replicate:

- keep completed-chunk memory
- emit multiple memory slots per completed chunk
- still attend only to prior chunk slots
- still use a zero-init output projection

Implementation:

- generalized `src/chunk_memory.py` with `CompletedChunkMemoryConfig.num_slots`
- new env knob in `train_gpt.py`: `CCM_NUM_SLOTS`

Local verification:

- `./.venv/bin/python -m py_compile train_gpt.py src/chunk_memory.py tests/unit/test_chunk_memory.py tests/unit/test_model.py`
- `./.venv/bin/python -m pytest -q tests/unit/test_chunk_memory.py tests/unit/test_model.py`

200-step selector runs on the current best single-slot base config (`CCM_CHUNK_SIZE=32`, `CCM_D_MEM=64`, seed `1337`):

- `CCM_NUM_SLOTS=2`
  - run: `mccm_compile_canary_chunk32_d64_slots2_20260417bc`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.47546538`
  - `step_avg:42.61ms`
- `CCM_NUM_SLOTS=4`
  - run: `mccm_compile_canary_chunk32_d64_slots4_20260417bd`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.48893652`
  - `step_avg:45.23ms`

Comparison to the single-slot selector at the same chunk/d_mem family:

- single-slot `CCM_CHUNK_SIZE=32`, `CCM_D_MEM=64` long run already improved strongly at `2000` steps
- but these multi-slot `200`-step selectors are materially worse than the single-slot selector behavior

Current read after this follow-up:

- single-slot CCM with `D_MEM=64` is still the strongest pivot variant seen so far
- multi-slot CCM is not yet promising on the first bounded selectors
- the current evidence does not justify promoting `chunk32/d64` over baseline
- if work continues, it should move to a different nearby memory formulation rather than keep sweeping the same single-slot CCM lane

## 2026-04-16 follow-up: compiled short probes after compile-env fix

I later recovered a clean compiled probe lane on Spark by exporting:

- `C_INCLUDE_PATH=/home/kuna/miniconda3/envs/verso/include/python3.12`
- `CPLUS_INCLUDE_PATH=/home/kuna/miniconda3/envs/verso/include/python3.12`

That clears the local Triton/Inductor `Python.h` failure and lets these memory variants run under `torch.compile` on the current box.

Shared probe config:

- `NUM_LAYERS=6`
- `MODEL_DIM=256`
- `NUM_HEADS=4`
- `NUM_KV_HEADS=2`
- `MLP_MULT=2`
- `TRAIN_SEQ_LEN=128`
- `TRAIN_BATCH_TOKENS=8192`
- `VAL_TOKEN_LIMIT=8192`
- `ITERATIONS=50`
- `WARMUP_STEPS=5`
- `WARMDOWN_ITERS=0`
- `MAX_WALLCLOCK_SECONDS=0`
- `ENABLE_TORCH_COMPILE=1`

Matched baseline:

- `baseline_compile_camprobe_20260416e`
- `final_int8_zlib_roundtrip_exact val_bpb:2.64415552`
- `step_avg:41.34ms`

## 2026-04-16 follow-up: integrated completed-chunk attention memory (CAM)

Implementation:

- module: `src/chunk_memory_attention.py`
- trainer/model wiring: `train_gpt.py`
- local regression coverage:
  - `tests/unit/test_chunk_memory_attention.py`
  - `tests/unit/test_model.py`

Compiled probe results:

- `cam_compile_selector_chunk32_slots1_20260416f`
  - `CAM_CHUNK_SIZE=32`
  - `CAM_NUM_SLOTS=1`
  - `val_bpb:2.65039314`
  - `step_avg:54.44ms`
- `cam_compile_selector_chunk32_slots2_20260416g`
  - `CAM_CHUNK_SIZE=32`
  - `CAM_NUM_SLOTS=2`
  - `val_bpb:2.65767310`
  - `step_avg:56.70ms`
- `cam_compile_selector_chunk32_slots1_alpha05_20260416h`
  - `CAM_CHUNK_SIZE=32`
  - `CAM_NUM_SLOTS=1`
  - `CAM_SCORE_ALPHA=0.5`
  - `val_bpb:2.64902349`
  - `step_avg:54.14ms`

Read:

- CAM is technically viable and compile-stable after the include-path fix
- but on the matched compiled short probe it is slower than baseline and worse in capped val bpb
- reducing CAM memory-logit scale from `1.0` to `0.5` did not materially improve it

## 2026-04-16 follow-up: slot-attention chunk pooling

I also upgraded CCM pooling so slots can be formed by learned attention over tokens inside each completed chunk, instead of additive slot embeddings on top of one mean summary.

Implementation:

- updated `src/chunk_memory.py`
- local regression coverage stayed green in:
  - `tests/unit/test_chunk_memory.py`
  - `tests/unit/test_model.py`

Compiled probe results:

- `ccm_compile_selector_chunk32_d64_slotattn_20260416j`
  - `CCM_CHUNK_SIZE=32`
  - `CCM_D_MEM=64`
  - `CCM_NUM_SLOTS=1`
  - `CCM_POOLING_TYPE=slot_attn`
  - `val_bpb:2.64707862`
  - `step_avg:74.07ms`
- `ccm_compile_selector_chunk32_d64_slots2_slotattn_20260416i`
  - `CCM_CHUNK_SIZE=32`
  - `CCM_D_MEM=64`
  - `CCM_NUM_SLOTS=2`
  - `CCM_POOLING_TYPE=slot_attn`
  - `val_bpb:2.65413648`
  - `step_avg:71.28ms`

Read:

- learned slot-attention pooling preserves causality and zero-init behavior
- the one-slot slot-attention version stays closer to baseline than CAM
- but neither one-slot nor two-slot slot-attention pooling beats the matched baseline compiled short probe

## Current read

- exact-v1 LAO is parked for this use-case
- single-slot mean-pooled CCM remains the best completed-chunk-memory lane overall
- integrated CAM and slot-attention CCM are both technically viable but not promoted by current evidence
- the current question is no longer systems viability; it is whether another nearby memory architecture is worth trying, or whether this whole family is simply not giving enough value on this benchmark

## 2026-04-17 pivot beyond completed-chunk memory: CMOD

I moved beyond the completed-chunk-memory family and tried chunk-conditioned MLP modulation instead.

Summary:

- branch: `CMOD`
- implementation:
  - `src/chunk_modulation.py`
  - `train_gpt.py`
- idea:
  - completed chunks build a recurrent chunk-state sequence
  - each token receives the previous completed chunk state
  - that state modulates the MLP input through a zero-initialized `(scale, shift)` projection

Spark compiled results on the shared `6x256`, `seq=128`, `batch_tokens=8192` screen:

- full CMOD (`CMOD_RECURRENCE_TYPE=gru`)
  - short selector: `2.63697452` at `82.47ms`
  - `200` steps: `2.41490794` at `69.93ms`
  - `2000`-step seeds:
    - `1337`: `2.05099678`
    - `1338`: `2.05089594`
    - `1339`: `2.04462280`
- matched baseline `2000`-step seeds:
  - `1337`: `2.05452102`
  - `1338`: `2.05137990`
  - `1339`: `2.05330882`

Three-seed averages:

- baseline: `2.05306991`
- full CMOD: `2.04883851`
- delta: `-0.00423140` bpb for full CMOD

Cheaper CMOD recurrence follow-up:

- `CMOD_RECURRENCE_TYPE=input_only`
- this removes the recurrent state-to-state projections but keeps the same causal contract and zero-init modulation head
- it improved the short selector and one long run, but failed the matched replicate:
  - seed `1337`: `2.05046559`
  - seed `1338`: `2.05937308`

Current read:

- completed-chunk memory itself is no longer the best live lane
- full CMOD is now the strongest screened post-LAO candidate
- the cheaper `input_only` recurrence is parked
- next real gate is not more Spark-only interpretation; it is confirmation on the official `8xH100` path

## 2026-04-17 official H100 follow-up

I carried full `CMOD` to the real `8xH100` lane.

What passed:

- `1xH100` preflight baseline smoke
- `8xH100` preflight baseline `1gpu`
- `8xH100` preflight baseline `8gpu`
- `8xH100` preflight `CMOD` `8gpu`

The tiny H100 preflight was directionally positive but expensive:

- baseline `8gpu`: `val_bpb=5.76144372`, `step_avg=5740.70ms`
- `CMOD` `8gpu`: `val_bpb=5.72825160`, `step_avg=11372.67ms`

Then I ran the proper wallclock-limited official-lane config with:

- `USE_CMOD=1`
- `CMOD_CHUNK_SIZE=32`
- `CMOD_RECURRENCE_TYPE=gru`
- default repo training shape (`9x512`, `batch_tokens=524288`, `seq=1024`, `MAX_WALLCLOCK_SECONDS=600`)

Observed:

- `step:1000/20000 val_bpb:1.9703`
- `step:2000/20000 val_bpb:3.6064`
- `step:2600/20000 ... cmod_proj_norm:169.395844`

Read:

- this is not a small throughput-only tax; the branch is unstable under the real official setting
- `CMOD` is therefore parked as a non-promoted branch for the 10-minute `8xH100` track
- do not spend more H100 budget on this branch without a materially different stabilization idea

## 2026-04-16 follow-up: recurrent completed-chunk variants

I also tried two recurrent follow-ups that keep the completed-chunk causality contract but replace the raw chunk-memory mechanism:

- CRM:
  - each completed chunk summary updates a recurrent chunk state
  - tokens query prior recurrent states through the same zero-init residual pattern
- CRS:
  - each completed chunk summary updates a recurrent chunk state
  - each token receives only the immediately previous completed recurrent state through a zero-init residual projection
  - no extra memory-attention softmax

Implementation:

- `src/chunk_recurrent_memory.py`
- `train_gpt.py`
- local coverage:
  - `tests/unit/test_chunk_recurrent_memory.py`
  - `tests/unit/test_chunk_recurrent_state.py`
  - `tests/unit/test_model.py`

Shared compiled probe config:

- `NUM_LAYERS=6`
- `MODEL_DIM=256`
- `NUM_HEADS=4`
- `NUM_KV_HEADS=2`
- `MLP_MULT=2`
- `TRAIN_SEQ_LEN=128`
- `TRAIN_BATCH_TOKENS=8192`
- `VAL_TOKEN_LIMIT=8192`
- `ITERATIONS=50`
- `WARMUP_STEPS=5`
- `WARMDOWN_ITERS=0`
- `MAX_WALLCLOCK_SECONDS=0`
- `ENABLE_TORCH_COMPILE=1`

Results:

- CRM
  - run: `crm_compile_selector_chunk32_d64_20260416l`
  - `CRM_CHUNK_SIZE=32`
  - `CRM_D_MEM=64`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.66115912`
  - `step_avg:73.94ms`
- CRS
  - run: `crs_compile_selector_chunk32_20260416o`
  - `CRS_CHUNK_SIZE=32`
  - `final_int8_zlib_roundtrip_exact val_bpb:2.65034999`
  - `step_avg:71.36ms`

Read:

- both recurrent variants are technically viable on the compiled Spark lane
- CRS is cheaper and closer to baseline than CRM
- but both are still slower than baseline and still slightly worse than the matched baseline short probe

Updated current read:

- single-slot mean-pooled CCM remains the strongest completed-chunk-memory result seen so far
- CAM, slot-attention CCM, CRM, and CRS all compile and train, but none beat the matched baseline short probe
- the remaining question is whether there is a fundamentally different architecture worth trying, or whether this entire completed-chunk-memory family should be treated as negative/inconclusive for this benchmark
