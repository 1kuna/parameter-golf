# RunPod Low-Risk Workflow

Goal: spend the OpenAI credits only on decisive checks.

## Provisioning policy

Do not start with a multi-node cluster.

Use this order instead:

1. optional but safer: one `1xH100` pod for image/runtime validation
2. only after that passes: one single-node `8xH100` pod for the official-lane preflight

Why:

- multi-node adds avoidable NCCL/network failure modes
- a single-node `8xH100` pod matches the challenge performance surface closely enough
- the new preflight script already covers compile, data, tokenizer, distributed launch, and the candidate `CMOD` smoke

## Repo preflight script

Use:

```bash
python preflight_h100.py --help
```

Modes:

- `static`
  - file layout
  - `torchrun`
  - Python headers
  - tokenizer vocab check
  - train/val shard validation
  - CUDA/NCCL/bfloat16 visibility
- `baseline-1gpu`
  - static checks plus a tiny compiled baseline smoke on one GPU
- `baseline-8gpu`
  - static checks plus a tiny compiled baseline smoke on all visible GPUs
- `cmod-8gpu`
  - static checks plus a tiny compiled `CMOD` smoke on all visible GPUs
- `full`
  - static checks
  - `baseline-1gpu`
  - `baseline-8gpu`
  - `cmod-8gpu`

The smoke runs are intentionally tiny:

- `ITERATIONS=2`
- `WARMUP_STEPS=1`
- `TRAIN_SEQ_LEN=128`
- `TRAIN_BATCH_TOKENS=4096`
- `VAL_TOKEN_LIMIT=4096`

This is enough to catch:

- compile failures
- tokenizer/data path mismatches
- DDP/NCCL launch failures
- missing final metric lines
- obvious `CMOD` wiring regressions

## Candidate under test

Current screened candidate:

- `USE_CMOD=1`
- `CMOD_CHUNK_SIZE=32`
- `CMOD_RECURRENCE_TYPE=gru`

## Suggested remote sequence

### Safer two-step path

On a `1xH100` pod:

```bash
python preflight_h100.py \
  --expected-gpus 1 \
  --gpu-name-substring H100 \
  --data-path ./data/datasets/fineweb10B_sp1024 \
  --tokenizer-path ./data/tokenizers/fineweb_1024_bpe.model \
  --mode baseline-1gpu
```

If that is clean, stop the pod.

On a single-node `8xH100` pod:

```bash
python preflight_h100.py \
  --expected-gpus 8 \
  --gpu-name-substring H100 \
  --data-path ./data/datasets/fineweb10B_sp1024 \
  --tokenizer-path ./data/tokenizers/fineweb_1024_bpe.model \
  --mode full
```

Promotion rule:

- if `baseline-8gpu` fails, stop
- if `baseline-8gpu` passes but `cmod-8gpu` fails, stop
- only if `full` passes cleanly do we run the larger matched canaries in [CMOD_H100_CONFIRMATION.md](/Users/zach/Documents/Git/parameter-golf/CMOD_H100_CONFIRMATION.md)

## Dry run

Before touching any remote hardware, you can inspect the exact commands:

```bash
python preflight_h100.py --mode full --dry-run
```
