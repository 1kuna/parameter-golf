# Local MLX Benchmarks

These were run on the local Apple Silicon machine against the cached FineWeb data in
`data/datasets/fineweb10B_sp1024/`. They are development-only probes, not leaderboard
results and not predictive of Spark/H100 throughput.

## 1. Compute-only loss+grad benchmark

Setup:

- model: 4 layers, dim 128, heads 4, kv_heads 2, seq_len 128
- batch: 4096 tokens from local FineWeb cache
- LAO config: `chunk_size=32`, `d_kq=8`, `d_lao=64`, `smoothing_steps=1`
- measurement: warmed `nn.value_and_grad(...)` calls, no optimizer step

Result:

- baseline: `avg_step_ms=6.08`, `tok_s=673301`, `loss=6.9326`
- LAO: `avg_step_ms=8.36`, `tok_s=490233`, `loss=6.9326`
- LAO / baseline step-time ratio: `1.373`

Interpretation:

- On this tiny MLX config, the explicit LAO attention path is slower than the baseline fast path, which is the expected direction.
- The ratio is only a local dev signal. It is not a substitute for the real Spark gate.

## 2. Tiny fixed-batch optimizer wakeup check

Setup:

- same tiny model and batch as above
- 5 optimizer steps on a fixed batch
- compare active LAO vs `LAO_FREEZE_K_PROJ=1`

Result:

### `lao_active`

- losses: `6.9333, 6.7747, 5.1513, 4.4350, 4.1862`
- final loss: `4.1862`
- final `lao_k_proj_norm`: `0.634001`

### `lao_frozen`

- losses: `6.9333, 6.7725, 5.1504, 4.4330, 4.1837`
- final loss: `4.1837`
- final `lao_k_proj_norm`: `0.000000`

Interpretation:

- The ablation hook behaves correctly: frozen `k_proj` stays exactly zero.
- LAO active clearly wakes up on-device (`k_proj` norm grows off zero).
- This fixed-batch overfit check does **not** yet show a positive LAO signal; the active path was marginally worse here. Treat this as an implementation sanity check, not an architecture verdict.
