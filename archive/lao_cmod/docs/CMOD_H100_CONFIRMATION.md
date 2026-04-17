# CMOD H100x8 Confirmation

This was the next manual gate after the Spark screening runs.

## Candidate

The current screened candidate is full chunk-conditioned MLP modulation:

- `USE_CMOD=1`
- `CMOD_CHUNK_SIZE=32`
- `CMOD_RECURRENCE_TYPE=gru`

Spark screening summary:

- matched baseline three-seed average: `2.05306991`
- matched full-CMOD three-seed average: `2.04883851`
- delta: `-0.00423140` bpb for full CMOD

Treat this as a candidate only until it holds on the official `8xH100` lane.

## Outcome

This gate is now closed and `CMOD` is parked for the official 10-minute lane.

What passed:

- `1xH100` preflight:
  - compiled baseline smoke completed cleanly
- `8xH100` preflight:
  - compiled baseline `1gpu`, compiled baseline `8gpu`, and compiled `CMOD` `8gpu` all completed cleanly
  - tiny compiled `CMOD` smoke stayed directionally positive:
    - baseline `8gpu`: `val_bpb=5.76144372`, `step_avg=5740.70ms`
    - `CMOD` `8gpu`: `val_bpb=5.72825160`, `step_avg=11372.67ms`

What failed:

- the proper wallclock-limited official-lane `CMOD` run on `8xH100` diverged badly
- best seen metric was only:
  - `step:1000/20000 val_bpb:1.9703`
- then it degraded:
  - `step:2000/20000 val_bpb:3.6064`
  - `step:2600/20000 train_loss:4.9338 ... cmod_proj_norm:169.395844`
- the run was manually stopped after the instability was clear

Read:

- `CMOD` is infrastructure-valid on the official hardware
- `CMOD` is not competitive or stable enough for the official 10-minute lane in its current form
- do not spend more `8xH100` budget on this branch without a substantial redesign or a strong local/Spark reason

## Small matched canary

Run the same small compiled config first on `8xH100` before touching the full wallclock-limited lane.

Baseline:

```bash
RUN_ID=baseline_h100_cmod_canary \
ENABLE_TORCH_COMPILE=1 \
TRAIN_SEQ_LEN=128 \
TRAIN_BATCH_TOKENS=8192 \
VAL_BATCH_SIZE=8192 \
VAL_TOKEN_LIMIT=65536 \
NUM_LAYERS=6 \
MODEL_DIM=256 \
NUM_HEADS=4 \
NUM_KV_HEADS=2 \
MLP_MULT=2 \
ITERATIONS=2000 \
WARMUP_STEPS=20 \
WARMDOWN_ITERS=0 \
VAL_LOSS_EVERY=2000 \
TRAIN_LOG_EVERY=200 \
MAX_WALLCLOCK_SECONDS=0 \
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

Candidate:

```bash
RUN_ID=cmod_h100_canary \
USE_CMOD=1 \
CMOD_CHUNK_SIZE=32 \
CMOD_RECURRENCE_TYPE=gru \
ENABLE_TORCH_COMPILE=1 \
TRAIN_SEQ_LEN=128 \
TRAIN_BATCH_TOKENS=8192 \
VAL_BATCH_SIZE=8192 \
VAL_TOKEN_LIMIT=65536 \
NUM_LAYERS=6 \
MODEL_DIM=256 \
NUM_HEADS=4 \
NUM_KV_HEADS=2 \
MLP_MULT=2 \
ITERATIONS=2000 \
WARMUP_STEPS=20 \
WARMDOWN_ITERS=0 \
VAL_LOSS_EVERY=2000 \
TRAIN_LOG_EVERY=200 \
MAX_WALLCLOCK_SECONDS=0 \
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

Record:

- `final_int8_zlib_roundtrip_exact val_bpb`
- `step_avg`
- `Total submission size int8+zlib`

## Promotion rule

Promote only if the `8xH100` canary still shows a real sign win and the throughput hit looks tolerable.

If the sign flips or the throughput cost is clearly too large, park CMOD and do not spend more H100 time on it.

## Full official lane

Only run this if the small `8xH100` canary is still positive.

Use the current official baseline training shape from `README.md` / `train_gpt.py`, then repeat it with:

- `USE_CMOD=1`
- `CMOD_CHUNK_SIZE=32`
- `CMOD_RECURRENCE_TYPE=gru`

Compare:

- official final `val_bpb`
- wallclock fit under the challenge cap
- compressed submission size

This official-lane run was attempted and failed the gate; the branch is now parked.
