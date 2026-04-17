# Learned Attention Orienter (LAO) — Parameter Golf Prototype Spec

## Context

This spec describes a prototype submission for OpenAI's Parameter Golf challenge. The novel contribution is the **Learned Attention Orienter (LAO)**: a tiny input-conditioned module that writes a structured prior over attention logits, which exact attention then sharpens. The hypothesis is that at 16MB, explicit attention priors let each parameter do more work than a pure transformer of the same size.

The idea originated from an intuition about diffusion shaping attention. Two independent LLM reviews (GPT Pro and Claude) converged on the same mechanical formalization: drop the diffusion framing, keep the "cheap prior + exact attention" structure, implement as additive pre-softmax logit bias. This spec uses that formalization.

### Hard constraints (from Parameter Golf rules)

- **Artifact:** ≤16,000,000 bytes (raw code bytes + compressed model bytes combined). Quantization scheme is not fixed by the rules — int8 is the v1 default, but Phase 5b explores int6/mixed precision.
- **Training:** ≤10 minutes on 8×H100 SXM
- **No pretrained weights** shipped in artifact; training from random init
- **No network access** during evaluation
- **Evaluation:** bits-per-byte on held-out FineWeb

### Submission targets

Per OpenAI's own framing in the repo README: *"Breakthrough ideas are rarely immediately state-of-the-art... If you have an idea you believe in, consider ignoring step times early on."* And: text diffusion is on their explicit Requests for PRs list, which means the diffusion-flavored origin of LAO is aligned with stated wishlist items.

**Primary target: non-record track.** Submit LAO with a write-up that demonstrates signs-of-life at matched-step-count vs baseline. Success metric is "LAO + attention beats vanilla attention at the same number of training steps," not "beats current SOTA." This is the right home for a research-shape idea per OpenAI's explicit guidance.

**Conditional secondary target: record track.** Only attempt if the non-record results are strong enough to be worth a tuning campaign. The bar is brutal: record-track requires beating the **current SOTA at submission time** (check the leaderboard PR list when ready) by ≥0.005 nats with p<0.01 across multiple runs. The leaderboard moves; don't anchor on a specific BPB number from when this spec was written. Beating the naive baseline is not sufficient.

---

## Architecture

### High-level data flow

```
tokens
  │
  ▼
[embedding]
  │
  ▼
[transformer block 1]
  │  ├── shared LAO(hidden_states_1) → factored prior B_1
  │  └── attention uses QK^T + B_1
  ▼
[transformer block 2]
  │  ├── shared LAO(hidden_states_2) → factored prior B_2
  │  └── attention uses QK^T + B_2
  ▼
   ...
  ▼
[transformer block N]
  │  ├── shared LAO(hidden_states_N) → factored prior B_N
  │  └── attention uses QK^T + B_N
  ▼
[unembedding]
  │
  ▼
next-token logits

Note: ONE LAO module instance, reused at each layer with that
layer's input hidden states. Output is a factored representation
(per-token Q_lao + per-completed-chunk K_lao), never a dense (T,T) matrix.
```

### The LAO module

**Purpose:** Given hidden states at the input of each transformer layer, produce a structured prior over where each attention head should look, cheaply, so exact attention doesn't have to discover relational structure from scratch.

**Input:** layer-input hidden states `X ∈ ℝ^(T × d_model)`. LAO is shared across layers but called fresh at each layer with that layer's input, so later layers' priors reflect computation already done by earlier layers. (Earlier draft fed only embeddings; revised per review feedback for stronger gradient signal.)

**Output API:** a **factored representation** of the additive bias. The conceptual object is `B ∈ ℝ^(L × H × T × T)` but this is *never materialized as a dense tensor in production code* — only inside debug tests where T is small. Attention consumes the factored form directly: per-token queries `Q_lao ∈ ℝ^(T × H × d_kq)` and per-completed-chunk keys `K_lao ∈ ℝ^(K × H × d_kq)`, plus chunk-assignment metadata. Bias is computed inline as `B_h(i, j) = (Q_lao[i, h] · K_lao[chunk(j), h]^T) / sqrt(d_kq)` for cross-chunk pairs.

#### Causality contract (first-class architectural requirement)

LAO must be **prefix-causal**: the bias produced for query position `i` may depend only on tokens `0..i`, never on `i+1..T-1`. The lower-triangular mask applied inside attention does *not* protect against LAO causality violations — by the time the mask is applied, the bias for position `i` may already be contaminated with future-token information from the LAO computation itself.

Concrete consequences:
- Pooling must be over **completed chunks only** (chunk `b`'s summary `c_b` is computed only after chunk `b` is fully observed, never with partial in-progress features).
- Per-token query `q_i` must derive from `hidden_state_i` of a causal transformer (so `q_i` depends only on tokens `0..i`).
- Per-chunk key `k_b` for `b < chunk(i)` must derive only from `c_b`, not from any later chunk.
- Smoothing convolutions on `K_lao` must be causal along the chunk dimension (left-only kernel, no symmetric padding, applied only across completed chunks).
- Test fixture: synthetic input where the suffix is replaced with random noise must produce identical token-level bias `B(i, j)` for the prefix positions vs. the unmodified input. This is the gold-standard causality check.

This contract is non-negotiable. Any LAO implementation that fails the causality test is broken regardless of how good its loss numbers look.

#### v1 emission form (per-token causal queries × completed-chunk keys)

The v1 implementation uses **per-token causal queries against completed-chunk keys**. This is the corrected architecture; an earlier draft used static `s[h, a, b]` chunk-pair scores, which has a subtle but fatal causality leak (see "Why not static chunk-pair scores" below).

**Mechanics:**

```
1. Causal pool: when chunk b is fully completed (i.e. when current position
   crosses the boundary out of chunk b), compute and cache the chunk summary
   c_b ∈ ℝ^d_lao = pool(tokens in chunk b). Cached once, reused for all
   later queries. Chunks not yet completed have no summary.

2. Per-chunk key projection: for each completed chunk b, compute
   k_{h,b} = K_proj_h(c_b)   for each head h, k ∈ ℝ^d_kq

3. Per-token query projection: for each token i, compute
   q_{h,i} = Q_proj_h(hidden_state_i)   for each head h, q ∈ ℝ^d_kq
   This is automatically prefix-causal because hidden_state_i in a causal
   transformer depends only on tokens 0..i.

4. Cross-chunk-only bias (with scale control):
   B_h(i, j) = (q_{h,i}^T · k_{h, chunk(j)}) / sqrt(d_kq)   if chunk(j) < chunk(i)
   B_h(i, j) = 0                                              if chunk(j) == chunk(i)
   B_h(i, j) = -inf (masked by causal mask)                   if chunk(j) > chunk(i)

   Note the 1/sqrt(d_kq) scaling — required to keep B on the same order of
   magnitude as the QK^T/sqrt(d) attention logits it gets added to. Without
   this, once K_proj wakes up post-warmup, B can drift to scales that either
   dominate the softmax or get crushed by it. Match attention's convention.

5. Optional: smooth k_{h,b} along the chunk dimension with a left-only causal
   conv before computing the bias (≤3 steps, smooths only across completed
   chunks, never crosses into future chunks). See zero-output requirement
   below — smoothing must produce zero output when input is zero.
```

#### Zero-output requirement for the K-side path (preserves init equivalence)

Zero-init equivalence (`B = 0` at init) requires more than just zero-init `K_proj`. **Every operation downstream of `K_proj` must produce zero output when given zero input.** Otherwise `B` becomes nonzero at init and equivalence breaks silently.

Concrete rules:
- Smoothing conv (if used) has **zero bias** (or no bias term at all). A nonzero conv bias would turn `K_lao = conv(0) = bias ≠ 0`.
- No additive constants anywhere in the K-side path post-projection (no learned per-chunk offsets, no positional embeddings added to keys, etc.).
- Any normalization layers (e.g. RMSNorm) downstream of K_proj must be either omitted or have zero learnable bias/offset terms. RMSNorm with default scale=1 and no offset is OK because RMSNorm(0) = 0 (the norm of zero is undefined, but standard implementations return 0).
- If you want a learnable scale applied post-`K_proj`, initialize it such that the scale-of-zero is still zero (multiplicative scales are fine; additive ones are not).

Test: at init, assert `K_lao` is identically zero across all positions and heads. If this assertion fails, the equivalence claim is broken regardless of how `Q_lao` looks.

**Causality (precise version):** `q_{h,i}` depends on tokens `0..i` (causal transformer property — `hidden_state_i` includes the residual stream up to and including token `i`). `k_{h, chunk(j)}` for `chunk(j) < chunk(i)` depends only on tokens in chunks strictly before `chunk(i)`, which is a subset of `0..i_min` where `i_min` is the start of chunk `i`. Therefore `B_h(i, j) = (q_i · k_{chunk(j)}) / sqrt(d_kq)` for cross-chunk pairs depends on tokens `0..i` (via `q_i`) — which is strictly prefix-causal as required. The earlier draft incorrectly said "depends only up to the start of chunk `i`"; the precise statement is "depends only up to position `i`," which is exactly the prefix-causality contract.

**Why not static chunk-pair scores `s[h, a, b]` (rejected design):**

An earlier draft proposed emitting a static `s[h, a, b]` for `b < a` and broadcasting it across all tokens in chunk `a`. This has a hidden causality leak: row `s[h, a, *]` depends on chunk `a`'s feature, which is the pool of *all* tokens in chunk `a`, including tokens at positions `> i` for token `i` inside chunk `a`. So token `i`'s bias would be contaminated by future tokens in its own chunk. The "no current-chunk partial features" patch doesn't fix this — by the time you use row `s[h, a, *]`, you've used chunk `a`'s feature, which means you've used all of chunk `a`. Per-token queries fix this by definition: token `i`'s query depends only on token `i`'s hidden state, which is causal by construction.

**Factored API (what attention consumes):**

LAO emits two tensors per layer call:
- `Q_lao ∈ ℝ^(T × H × d_kq)` — per-token queries
- `K_lao ∈ ℝ^(K_completed × H × d_kq)` — per-completed-chunk keys

Plus the chunk-assignment function `chunk: position → chunk_index`.

Attention computes `B_h(i, j) = (Q_lao[i, h] · K_lao[chunk(j), h]) / sqrt(d_kq)` on the fly for cross-chunk pairs, adds to logits, never materializes dense (T,T) **as a performance target** (see Systems section below for why this is a target, not an assumption). The bias computation cost is O(T · K · d_kq) — tiny because both K and d_kq are small.

#### Chunking under variable sequence length (v1 chooses fixed c)

The challenge allows evaluation at arbitrary sequence length. Two options for handling this:

- **Fixed K (chunk count constant):** K is fixed (e.g. K=64), chunk size `c = ceil(T/K)` grows with sequence length. LAO compute stays O(K) regardless of T. Downside: at long context, each chunk is huge and LAO becomes very coarse — the prior degrades exactly when long-range help would matter most.
- **Fixed c (chunk size constant):** chunk size `c` is fixed (e.g. c=64 tokens), `K = ceil(T/c)` grows with T. LAO resolution stays constant. Downside: LAO branch compute grows as O(T · K · d_kq) = O((T²/c) · d_kq), which is still much smaller than full attention O(T² · d) since `d_kq << d` and the K-dimension is `T/c`.

**v1 choice: fixed c.** Reasoning:
1. The prior's purpose is to remain informative at scale. A coarse-becomes-useless prior at long context defeats the stated value proposition.
2. At realistic eval lengths (~2K-4K tokens) and c=64, K stays manageable (~32-64). LAO bias compute is still vanishingly small vs total attention.
3. If future work pushes to very long contexts (10K+), revisiting this decision becomes a real cost. v2 might adopt log-spaced or hierarchical chunks at that point. Out of scope for v1.

Concretely: v1 hardcodes `c` as a config constant. `K` is derived per-batch from `T`. Tests run at multiple T values to verify correct behavior under variable sequence length.

#### v1 expressiveness profile (state plainly, don't hide)

With per-token queries × completed-chunk keys, v1 is **per-token query-conditioned but chunk-granularity on the key side**. Each token gets its own query reflecting its specific context up to position `i`. Keys are coarse summaries of completed chunks. So token `i`'s bias toward content in chunk `b` (`b < chunk(i)`) varies per token, but the "candidate items being attended to" are at chunk granularity, not token granularity within prior chunks.

This is intentional and acceptable for MVP because:
- The value proposition is "directional orientation" not "exact token retrieval." Coarse chunk-level keys are appropriate for orientation.
- Within-chunk attention (where token-level resolution matters) is handled by exact QK^T, which v1 doesn't touch.
- Per-token keys would 4×-16× the key projection compute and lose the "orientation" framing.

**Deferred (post-MVP, do not implement in v1):**
- Option A: low-rank per-head bias `B_h = U_h V_h^T`, prefix-causal
- Option C: content-conditioned ALiBi `B(i,j) = f(|i-j|, content(i), content(j))`
- Within-chunk LAO contribution (would require additional per-token-within-chunk handling)
- Per-token keys (every key position gets its own k_j instead of sharing chunk-level keys)

A/C have legitimate appeal but adding them to v1 fragments engineering effort. They become Phase 7 ablations *only if* v1 shows signal. Within-chunk LAO and per-token keys are post-MVP possibilities if v1's chunk-granularity-key behavior turns out to be a bottleneck.

### Attention modification

Standard attention:
```
A_h = softmax(Q_h K_h^T / √d_h + M_h)
```

LAO-augmented attention:
```
A_h = softmax(Q_h K_h^T / √d_h + B_h + M_h)
```

Where:
- `B_h` is the LAO-emitted prior for head h, computed from the factored form
- `M_h` is the usual causal mask

#### Zero-initialized output projection (replaces earlier λ scheme)

Earlier draft used a learnable scalar λ initialized near zero. **Revised per review:** instead, initialize the **K_proj layer of the LAO module** to exactly zero (or equivalently Q_proj — pick one; convention is K_proj since it's smaller). This makes `K_lao = 0` at init, which makes `B = (Q_lao · K_lao^T) / sqrt(d_kq) = 0` at init.

Consequences (with corrected gradient analysis per second review):

- **At step 0:** LAO output is identically zero, so the model is exactly equivalent to a vanilla transformer of the same backbone shape and same RNG seed. Clean equivalence preserved.

- **At step 1 (backward pass):** because `y = W_out · h` and `W_out = 0`, the gradient flowing back through LAO is `∂L/∂h = W_out^T · ∂L/∂y = 0`. So **only the output projection itself receives gradient on step 1**, via `∂L/∂W_out = ∂L/∂y · h^T` (nonzero because `h` is nonzero from normal initialization upstream).

- **At step 2 onward:** `W_out` is now nonzero (slightly), so gradient flows back to all upstream LAO parameters normally. From this point on LAO trains end-to-end with the rest of the model.

- **Net effect:** a one-step warmup delay where only `W_out` updates. Out of thousands of training steps, this is nothing. This is the same mechanism used by ReZero and similar zero-initialized residual-branch techniques — well-understood pattern with no pathological behavior.

The earlier draft overclaimed by saying "LAO parameters receive gradient from step 1." Corrected: gradient reaches upstream LAO from step 2 onward. The unit test (in Phase 3) should verify this corrected behavior, not the wrong version.

If finer control is wanted later, a per-layer or per-head learnable scaling can be added on top of this scheme without changing its initialization properties.

### Parameter allocation

Two budgets, depending on which submission track is being targeted.

**v1 prototype budget (int8, post-hoc quantization):**
- Total artifact budget: 16,000,000 bytes (decimal MB, per challenge rules)
- Code bytes (`train_gpt.py`, raw UTF-8, **not compressed**): typically 50-200KB depending on inlined dependencies
- Compressed weight bytes (int8 + zlib): the rest, so ~15.5-15.9MB available for weights
- Backbone transformer: ~11-13M params at int8
- LAO module: ~300K-600K params (single-digit % of total)
- LAO is **shared across all layers** (not per-layer) to keep it small

(Earlier draft said code takes "~1-2MB after compression." Corrected: code is counted as raw UTF-8 bytes, not compressed bytes, per the challenge FAQ. Only the weights are compressed.)

**Stretched budget (int6 or mixed precision, Phase 5b):**
- Current strong leaderboard entries pack 20M+ params into <16MB via int5/int6/mixed quant.
- v1's int8-only budget is too conservative for any serious record-track ambition.
- Phase 5b pushes the same architecture to int6 or mixed int5/int6 quantization once v1 is proven stable.
- Target with int6: ~20-22M total params, LAO grows proportionally to ~600K-1M.

LAO internals (per-token-Q × completed-chunk-K v1, with d_lao = LAO's hidden dim, d_kq = LAO's per-head Q/K dim):
- Causal pooling (chunk summarizer): running mean or learned causal depthwise conv producing `c_b ∈ ℝ^d_lao` per completed chunk, ~30-50K params
- `Q_proj` (per-token query head): `d_model × H × d_kq`, normal init, ~100-200K params
- `K_proj` (per-chunk key head, **zero-init**): `d_lao × H × d_kq`, ~100-200K params (initialized to zero for B=0 at init)
- Causal smoothing conv on K_lao: negligible
- Total LAO: ~250-450K params (int8) / ~500K-900K (int6 stretched)

Note: with d_kq small (e.g. 16-32) and H ~8-16, the Q/K projections are cheap. The bias compute is `O(T · K_completed · d_kq)` which at T=2048, K=32, d_kq=16 is ~1M operations per layer — vanishingly small vs full attention's O(T² · d) ≈ 16M.

### Systems and throughput honesty

**v1 does not computationally narrow attention.** It still runs dense exact attention, just with an additional input-conditioned bias added to the logits before softmax. The hypothesis being tested is "better statistical guidance per parameter," not "cheaper attention."

This is a deliberate v1 choice. Sparse / narrowed attention based on LAO priors (e.g. only attending to the top-K predicted blocks) is post-MVP. Validating "does the prior help loss" before "does the prior also save compute" keeps the experimental variable isolated.

**Materialization of dense (T,T) bias is a performance target, not a math constraint.** The LAO math is correct whether you compute `B(i, j)` inline inside the attention kernel or pre-materialize it as a (T,T) tensor. What changes is throughput: pre-materializing breaks the fused-attention path on most kernels (FlashAttention and similar), which can collapse tokens/sec. The factored representation (`Q_lao`, `K_lao`, chunk_assignment) is engineered to allow inline computation inside attention, which is the throughput-friendly path. If a target kernel doesn't support a custom bias hook and forces (T,T) materialization, that's an acceptable correctness fallback but the throughput gate (Phase 3, Phase 6) must still pass.

Implementation order suggestion: implement the inline path first (against a fused-attention kernel that supports additive bias). Only if that's infeasible, fall back to materialization with the throughput penalty understood.

**Throughput risk:** adding an additive bias to attention logits **can break fused attention kernels** (FlashAttention and similar). If the LAO bias path forces materialized attention scores, throughput can collapse — and even a successful LAO run (loss-wise) will blow the 10-min wall-clock cap. Throughput must be measured early, not just at Phase 6.

Mitigation: throughput gates added to Phase 3 (does LAO+attention still hit acceptable tokens/sec on Spark?) and Phase 6 (wall-clock per step measured alongside step-matched loss). If throughput collapses, options are:
- Use FlashAttention's bias-supporting variants (some forks support additive bias)
- Materialize the (T,T) bias and accept the throughput hit (correctness preserved; record-track may become out of reach)
- Split LAO bias into a separate term that's added to attention output rather than to pre-softmax logits (different math; might lose the orientation property)
- Accept the throughput hit and submit only to non-record / unlimited compute track

---

## Repo layout

Fork `openai/parameter-golf`, add LAO-specific code. Keep changes minimal and clearly scoped.

```
parameter-golf-lao/
├── records/
│   ├── track_non_record_16mb/          # PRIMARY submission target
│   │   └── lao_v1/                     # submission dir
│   │       ├── train_gpt.py            # the submitted training script (REQUIRED)
│   │       ├── training_log.txt        # saved from training run, multiple seeds (REQUIRED)
│   │       ├── submission.json         # name, GitHub ID, val_bpb, metadata (REQUIRED)
│   │       ├── README.md               # canonical submission doc (REQUIRED) — motivation, architecture, results, related work, reproduction
│   │       ├── writeup.md              # OPTIONAL supplement; not on official checklist. README.md is the primary written deliverable.
│   │       ├── requirements.txt        # only if dependencies beyond baseline
│   │       └── final_model.int8.ptz    # OPTIONAL — not in official checklist; eval reproduces it
│   │
│   └── track_10min_16mb/               # SECONDARY (only if non-record results justify)
│       └── lao_v1/                     # same structure as above if attempted
│
├── src/
│   ├── lao/
│   │   ├── __init__.py
│   │   ├── module.py                  # LAO module (v1: per-token Q × completed-chunk K, prefix-causal)
│   │   ├── attention.py               # modified attention consuming factored bias
│   │   ├── model.py                   # full model with LAO-augmented transformer
│   │   └── config.py                  # hyperparameters as typed dataclass
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── loop.py                    # 10-min training loop
│   │   ├── data.py                    # FineWeb loading, tokenization, ordering
│   │   ├── optimizer.py               # Muon/AdamW setup
│   │   └── schedule.py                # LR schedule, warmup, decay
│   │
│   ├── compression/
│   │   ├── __init__.py
│   │   ├── quantize.py                # int8 quantization, QAT hooks
│   │   └── pack.py                    # zlib compression + artifact packing
│   │
│   └── eval/
│       ├── __init__.py
│       ├── bpb.py                     # local BPB computation for sanity checks
│       └── ablation.py                # ablation harness (LAO on/off, variants)
│
├── tests/
│   ├── unit/
│   │   ├── test_lao_module.py         # shapes, no-NaN, differentiability, param count
│   │   ├── test_lao_causality.py      # prefix-causality contract (gold-standard test)
│   │   ├── test_attention.py          # LAO-augmented attention sanity
│   │   ├── test_model.py              # end-to-end forward pass, zero-init equivalence
│   │   └── test_quantize.py           # round-trip quantization
│   │
│   ├── contract/
│   │   ├── test_artifact_size.py      # verify packed artifact ≤ 16MB
│   │   └── test_compression_pipeline.py  # round-trip int8+zlib works on baseline+LAO
│   │
│   └── smoke/
│       └── test_training_1min.py      # run a 1-min training on Spark, check loss drops
│
├── experiments/
│   ├── spark/                         # small-scale local runs on DGX Spark
│   │   └── configs/
│   └── h100/                          # scaled-up configs for 8xH100
│       └── configs/
│
├── scripts/
│   ├── train_local.py                 # run training on Spark for dev
│   ├── train_h100.py                  # run training on 8xH100 (triggers train_gpt.py)
│   ├── compress.py                    # take trained model → artifact
│   └── evaluate.py                    # run eval on a produced artifact
│
├── AGENTS.md                          # instructions for Codex
├── README.md                          # project overview + quickstart
└── pyproject.toml                     # deps, pinned
```

### What's in `train_gpt.py` vs `src/`

`train_gpt.py` is the **submission artifact**. It must be fully self-contained — no imports from `src/`. Dev happens in `src/` with tests; once stable, the relevant code is concatenated/inlined into `train_gpt.py` for submission. This keeps the 16MB code budget tight and forces clean separation.

A simple build step (`scripts/build_submission.py`) inlines chosen modules from `src/` into `train_gpt.py` before submission.

---

## Key design decisions

### 1. Additive pre-softmax logit bias (not attention weight replacement)

**Decision:** LAO output enters attention as `+ B_h` before softmax, not as a replacement for QK^T.

**Why:** attention weights are ephemeral normalized objects (they live on a simplex per row). Directly predicting attention weights forces the model into awkward constraints. Predicting pre-softmax logits is additive, unconstrained, and composes cleanly with learned QK.

**Why not replace QK^T:** loses the precise content-based discrimination transformers are good at. The whole point is complementing attention, not replacing it.

**Why not concatenate into representation:** becomes a different architecture (basically adding extra channels). Loses the clean "attention gets a prior" framing.

### 2. Shared LAO across layers, called on layer-input hidden states

**Decision:** one LAO module, reused at every transformer layer, called fresh at each layer with that layer's input hidden states.

**Why:** parameter efficiency. Per-layer LAO would multiply its cost by `L` (layer count). Shared LAO matches the intuition that "where to look" has cross-layer regularities worth capturing once. Calling on hidden states (rather than just embeddings) means later layers' priors reflect the model's intermediate computation, giving LAO richer context.

**Why not per-layer:** breaks the parameter budget. Each layer's attention still has its own QK, so per-layer specialization still happens through the Q, K projections, not through duplicated LAO.

**Why not embedding-only input:** earlier draft had this. Revised because feeding hidden states gives LAO access to information the model has already extracted, making later-layer priors more informative without growing the module.

**Tradeoff noted:** if LAO needs to provide different priors at different depths (e.g. early layers want local bias, late layers want global), shared LAO loses expressiveness. Mitigation: allow per-layer learnable scaling on top of shared LAO output (post-MVP).

### 3. Per-token Q × completed-chunk K (v1-only)

**Decision:** v1 implements **only** the per-token-causal-query × completed-chunk-key form. Low-rank and conditional-ALiBi alternatives are deferred to post-MVP ablations.

**Why:** **LAO branch** has clearly bounded compute — bias computation is O(T·K·d_kq) where K = T/c and d_kq is small (e.g. 16-32). At T=2048, c=64, d_kq=16, that's ~1M ops per layer, vanishingly small vs full attention's O(T²·d) ≈ 16M ops. Total attention remains dense O(T²·d) — v1 doesn't replace exact attention, it adds a prior to it. The per-token-Q × per-completed-chunk-K formulation is the cheapest way to get a per-token-conditioned bias that's also strictly prefix-causal.

**Why a single v1 form (not multi-form Phase 2):** earlier draft framed an Option B (block-level static-s) as "default" with A and C as alternatives. The static-s form turned out to have a hidden causality leak, which we caught only after multiple review rounds. Lesson: lock down ONE form that passes the gold-standard token-level causality test, validate it works, then ablate alternatives. Don't engineer three implementations of an idea that hasn't been proven yet.

**Deferred (post-MVP only):**
- Low-rank per-head bias (`B_h = U_h V_h^T`) — fall back here if v1 underperforms
- Conditional ALiBi (`B(i,j) = f(|i-j|, content(i), content(j))`) — closer to existing named approaches; ablation isolates whether LAO's novelty matters beyond known distance-based priors
- Per-token keys (every key position gets `k_j` instead of sharing chunk-level keys) — increases bias compute to O(T²·d_kq); only consider if v1's chunk-granularity-key behavior turns out to be the bottleneck

### 4. Zero-initialized K_proj (replaces λ scheme)

**Decision:** `K_proj` (the per-chunk key projection inside LAO) is initialized to zero. No separate learnable scalar λ. All ops downstream of K_proj must produce zero when given zero input (smoothing conv has zero or no bias, no additive constants on the K-side path).

**Why:** at step 0, `K_lao = 0`, so `B = (Q_lao · K_lao^T) / sqrt(d_kq) = 0` everywhere. The model is exactly equivalent to a vanilla transformer of the same backbone shape. Clean equivalence preserved.

The gradient story has a one-step warmup, which is fine:
- **Step 1:** `B = Q_lao · 0 = 0` everywhere. Backward through `B`: `∂L/∂Q_lao = (∂L/∂B) · 0 = 0` and `∂L/∂(K_proj weights) = (∂L/∂K_lao) · c_b^T` where `∂L/∂K_lao` is nonzero (it flows from the loss through `B = Q · K^T` with Q nonzero from normal upstream init). So only K_proj receives nonzero gradient on step 1.
- **Step 2 onward:** K_proj is now nonzero (slightly), so `B` is nonzero, so all upstream LAO parameters (Q_proj, pooling, etc.) receive normal gradient flow. End-to-end training proceeds.

Net cost: one wasted step out of thousands. This is the same mechanism used by ReZero and similar zero-init residual-branch techniques — well-understood, no pathological behavior.

**Why not Q_proj instead:** symmetric, would also work. Convention pick: K_proj is smaller (one row per completed chunk × heads × d_kq, vs per-token × heads × d_kq for Q_proj), so initializing K_proj has slightly less impact on the param count touched by zero init. Either choice is mathematically valid; pick one and stick with it.

**Why not a learnable scalar λ initialized small (earlier draft):** when λ is small, gradients into the LAO module are scaled by λ on the way back. Early in training when LAO has nothing useful to say, λ stays small, suppressing gradient into LAO, which keeps LAO useless, which keeps λ small. Self-reinforcing failure mode. Zero-init K_proj has only a one-step warmup vs an indefinite suppression cycle, which is a clear win.

**Why not λ=1 fixed:** commits fully to LAO from step 0. If LAO is noisy early in training (likely), it poisons the backbone's learning.

**Why not gated (sigmoid):** adds parameters and another initialization choice. Zero-init K_proj is cheaper and has cleaner gradient properties.

### 5. End-to-end LM loss, no auxiliary distillation (Phase 2)

**Decision:** train LAO with only the standard next-token prediction loss.

**Why:** adds complexity and another hyperparameter (loss weighting). With 10 min of training, every minute on auxiliary loss is a minute not on the main task.

**Revisit in Phase 5 if:** LAO underperforms. An auxiliary loss that distills from a teacher's dense attention (computed on the fly) might accelerate LAO learning. But teacher computation costs real compute in a 10-min budget, so this is non-obvious.

### 6. Fork baseline, minimize diffs

**Decision:** fork openai/parameter-golf, keep the scaffolding (data loading, optimizer, eval) as-is. Only replace the model definition and attention mechanism.

**Why:** the baseline is tuned. Replacing things that aren't core to LAO invites bugs that look like LAO failing. Isolate the experimental variable.

---

## Build plan (phases with gates)

Total wall-clock budget: **16 days** (April 14 → April 30, 2026). Be aggressive about cutting scope. Target MVP by day 8.

### Phase 0 — Setup (Day 1)

**Goal:** repo forked, deps installed, baseline runs locally on Spark and on a 1×H100 RunPod.

**Steps:**
1. Fork `openai/parameter-golf`. Clone locally.
2. Set up Python env (`uv` or `pip`), pin deps from their `requirements.txt`.
3. Verify baseline `train_gpt.py` runs on DGX Spark at reduced scale (e.g. 1 min training). Expect memory errors; scale batch/seqlen down as needed.
4. Apply for OpenAI compute grant via the form in their README. Don't wait on it — proceed with the $25 initial credit.
5. Rent a 1×H100 pod. Verify baseline `train_gpt.py` runs there for the full 10-min training. Save baseline score.

**Gate 0:**
- [ ] Baseline runs to completion on Spark at reduced scale
- [ ] Baseline runs to completion on 1×H100, produces valid artifact
- [ ] Baseline BPB on held-out FineWeb recorded (this is the number to beat)
- [ ] Compute grant application submitted

### Phase 1 — Contracts and types (Day 2)

**Goal:** every module boundary has a typed interface. No implementations yet except stubs.

**Steps:**
1. `src/lao/config.py`: `LAOConfig` dataclass with all hyperparameters: `chunk_size` (c), `d_kq` (per-head Q/K dim, e.g. 16-32), `d_lao` (chunk-summary dim, e.g. d_model or smaller), `smoothing_steps` (0-3), `pooling_type` ("mean" / "conv" / "attn"), head count (typically matched to backbone). K is **derived** per-batch as `ceil(T/c)`, not configured directly. v1 uses fixed c, see "Chunking under variable sequence length" decision. The `1/sqrt(d_kq)` scaling factor is applied unconditionally inside attention; it doesn't need to be configurable.
2. `src/lao/module.py`: `LAO` class with typed signature:
   ```python
   class LAO(nn.Module):
       def forward(self, hidden_states: Tensor) -> AttentionPrior: ...
   ```
3. Define `AttentionPrior` as a typed container holding the **factored** representation:
   - `Q_lao: Tensor` of shape `(B, T, H, d_kq)` — per-token queries
   - `K_lao: Tensor` of shape `(B, K_completed, H, d_kq)` — per-completed-chunk keys
   - `chunk_assignment: Tensor` of shape `(T,)` — int mapping position → chunk index
   - Never a dense `(T, T)` tensor in production. Bias is computed on the fly inside attention as `Q_lao[i] · K_lao[chunk(j)]^T` for cross-chunk pairs.
4. `src/lao/attention.py`: function signature for LAO-aware attention:
   ```python
   def lao_attention(q, k, v, prior: AttentionPrior, mask) -> Tensor
   ```
   Note: no `lam` parameter. Equivalence to vanilla attention is achieved via zero-init of LAO's output projection (Q_proj or K_proj — pick one), not via an external scalar.
5. Write stubs that raise `NotImplementedError` but have correct signatures.

**Gate 1:**
- [ ] All type imports work
- [ ] `mypy src/lao/` passes with no errors
- [ ] Stub tests verify signatures exist
- [ ] `AttentionPrior` definition forbids dense (T,T) materialization in its type contract (only stores per-token Q + per-chunk K)

### Phase 1.5 — Compression pipeline sanity check (Day 2, after Phase 1)

**Goal:** verify the full quantization + zlib + packing pipeline works end-to-end on the *baseline* model before adding LAO. Catches pipeline bugs early so they don't get blamed on LAO later.

**Steps:**
1. Implement minimal `src/compression/quantize.py`: post-hoc int8 quantization of a state dict
2. Implement minimal `src/compression/pack.py`: zlib compression of quantized weights + size measurement
3. Run on baseline model state dict from Phase 0
4. Verify round-trip: quantize → compress → decompress → dequantize → forward pass produces output within ε of pre-compression
5. Verify packed size: code bytes + compressed weights ≤ 16,000,000

**Gate 1.5:**
- [ ] Round-trip test passes (output difference < 1e-3 on random batch)
- [ ] Baseline packs to ≤ 16MB
- [ ] Pipeline is deterministic (same input → same packed bytes)

### Phase 2 — LAO module (per-token Q × completed-chunk K, prefix-causal) (Days 3-4)

**Goal:** LAO module produces a valid prefix-causal per-token-query/per-chunk-key prior, verified by token-level unit tests including the strengthened causality contract.

**Steps:**
1. Implement causal pooling: maintain a running pool over tokens such that, when chunk `b` is fully completed, `c_b = pool(tokens in chunk b)` is computed and cached. Implementation can use a chunk-indexed reduction (segment_mean over the chunk-id assignment). **Do not include partial within-chunk features in v1** — chunk `b`'s summary is only computed and used after chunk `b` is fully observed.
2. Implement per-chunk key projection: a small `K_proj` linear layer per head (or shared with reshape) takes completed chunk summaries `c_b` to keys `k_{h,b} ∈ ℝ^d_kq`. Param count: `H × d_lao × d_kq`, should be ≤ 200K params.
3. Implement per-token query projection: a small `Q_proj` linear layer per head takes hidden states `h_i` to queries `q_{h,i} ∈ ℝ^d_kq`. Param count: similar to K_proj. Q_proj input is the layer-input hidden state (already prefix-causal).
4. Implement zero-initialized output projection: zero-init **either Q_proj or K_proj** (pick one — doesn't matter which; both achieve B = 0 at init). Convention: zero-init `K_proj` since it's smaller (one row per head per output dim, not per-token). Both biases (if present) also zero.
5. Implement optional causal smoothing: 1-D convolution along the chunk dimension of K_lao with left-only kernel and left-padding. Smooths only across completed chunks. Configurable 0-3 steps.
6. Unit tests in `test_lao_module.py`:
   - Output shapes: `Q_lao` is `(B, T, H, d_kq)`, `K_lao` is `(B, K_completed, H, d_kq)`
   - No NaN/Inf on random input
   - Determinism: same input → same output across two calls
   - Param count ≤ 1M
   - **Step-0 init:** at init, `K_lao` is identically zero across all positions and heads. This catches the case where smoothing-conv bias or some other downstream op produces nonzero output even when K_proj is zero.
   - **Step-1 gradient (norm-based):** at step 1 with random data, group the LAO parameters into named groups (zero-init projection, Q_proj, pooling, smoothing). For each group, compute the L2 norm of its gradient. Assert: the zero-init projection's gradient norm is above a small threshold (e.g. 1e-6); all other groups' gradient norms are below a small threshold (e.g. 1e-10). This is more robust than literal "all params have nonzero gradient" because individual weight gradients can round to zero.
   - **Step-2 gradient (norm-based):** after one optimizer step on the zero-init projection, run another forward+backward; now ALL group gradient norms are above the small threshold. Verifies end-to-end training proceeds normally from step 2.
7. **Strengthened causality test in `test_lao_causality.py` (gold standard, token-level, interior positions):**
   - For each query position `i ∈ test_positions` where `test_positions` includes a mix of:
     - Chunk boundaries: `0, c, 2c, ...` (catches off-by-one at boundaries)
     - Chunk interiors: `c/2, c-1, c+1, 3c/2, ...` (catches accidental use of in-progress chunk feature)
     - Spanning multiple chunks: pick at least 5 positions across at least 3 different chunks
   - For each test position `i`:
     - Construct input `X` of length T
     - Construct `X'` identical to `X` for positions `0..i` and random for positions `i+1..T-1`
     - Run LAO on both, get `Q_lao, K_lao, Q_lao', K_lao'`
     - Compute the actual token-level bias `B_h(i, j) = (Q_lao[i, h] · K_lao[chunk(j), h]) / sqrt(d_kq)` for both inputs, for every key position `j ≤ i`
     - Assert: `B_h(i, j) == B_h'(i, j)` bit-identically (within fp32 tolerance) for all valid `(i, j)` pairs with `j ≤ i`
   - This tests the **actual token-level bias** consumed by attention, not just internal chunk-key tensors. Interior positions specifically catch the bug class where in-progress chunk features leak. It would catch the bug in the rejected static-`s` design.

**Your call:** pooling implementation. Options:
- (a) Running mean via segment-id reduction — simplest, no params
- (b) Causal depthwise conv with left-padding (consumed only at chunk boundaries) — small param cost, can adapt
- (c) Causal attention pool with learned queries (run only at chunk boundaries) — more expressive, more params

Whichever you choose, it must:
- Run in O(T·d) time, not O(T²·d)
- Use ≤ 50K params for pooling
- Produce chunk summaries only after chunks are fully completed (no within-chunk leak)
- Pass the strengthened token-level causality test in `test_lao_causality.py`

**Gate 2:**
- [ ] `pytest tests/unit/test_lao_module.py -v` all green
- [ ] `pytest tests/unit/test_lao_causality.py -v` all green — token-level test (this is the most important test in the codebase)
- [ ] LAO forward pass runs without error at T=1024
- [ ] LAO param count ≤ 1M verified by test
- [ ] At init, zero-init projection produces `B = 0` exactly for all (i, j)

### Phase 3 — Attention integration (Day 5)

**Goal:** modified attention layer consumes the factored LAO prior, model forward pass works end-to-end, baseline equivalence verified at init.

**Steps:**
1. Implement `lao_attention`: standard QK^T/√d, plus `B_h(i, j) = (Q_lao[i, h] · K_lao[chunk(j), h]^T) / sqrt(d_kq)` for cross-chunk pairs (`chunk(j) < chunk(i)`), zero for within-chunk pairs, masked for future. Bias is computed inline using the chunk-assignment indexing — avoid materializing the dense (T,T) bias matrix as a performance target (see Systems section); fall back to materialization only if the kernel path requires it.
2. Implement `LAOBlock`: transformer block using LAO-augmented attention, calling shared LAO on the block's input hidden states.
3. Implement `LAOModel`: full model (embedding → N × LAOBlock → unembedding), LAO module instance shared across all blocks.
4. Re-run Phase 1.5 round-trip test on the new LAO-augmented model state dict (catches LAO-specific quantization issues early).
5. Unit tests:
   - Forward pass produces valid logits (no NaN, finite)
   - **Zero-init equivalence:** at initialization, model output is bit-identical (within fp32 tolerance) to a vanilla transformer of the same backbone shape. Naive "same seed" is **not sufficient** — LAO module construction consumes RNG draws, which would shift the backbone's random initialization vs. a vanilla model. Test must use one of:
     - **(preferred) Separate RNG streams:** backbone constructed from `gen_backbone`, LAO from `gen_lao`. Both versions of the test (vanilla and LAO-augmented) use identical `gen_backbone`. LAO's RNG consumption can't affect backbone init.
     - **(alternative) Construct-backbone-first ordering:** in both versions, the backbone is constructed and its RNG draws completed before LAO is constructed. Vanilla model omits the LAO-construction step entirely. Backbone draws are identical because they happen first in both cases.
   - **Step-1 gradient (norm-based):** at step 1, the zero-init projection's gradient norm is above a small threshold (e.g. 1e-6); all other LAO parameter groups (Q_proj, pooling, smoothing) have gradient norms below a small threshold (e.g. 1e-10). Math: `B = Q_lao · K_lao^T / sqrt(d_kq) = Q_lao · 0 = 0`, so all paths through `B` have zero gradient at step 1 except the path that produces `K_lao` from `K_proj` weights directly.
   - **Step-2 gradient (norm-based):** after one optimizer step, ALL LAO parameter groups have gradient norms above the small threshold. Verifies end-to-end training proceeds normally from step 2.
6. **Throughput probe (critical):** measure tokens/sec for vanilla baseline vs LAO-augmented model on Spark at matched batch/seqlen. Record ratio.

**Gate 3:**
- [ ] `pytest tests/unit/test_attention.py tests/unit/test_model.py -v` all green
- [ ] Zero-init equivalence test passes (LAO-augmented at init == vanilla)
- [ ] Step-1 and step-2 gradient tests pass
- [ ] LAO+model state dict passes round-trip compression test (re-run of Phase 1.5)
- [ ] Model forward at T=1024, batch=8 runs on Spark without OOM
- [ ] **Throughput ratio LAO/vanilla ≥ 0.7 on Spark.** If lower, attention kernel fusion is broken — investigate before proceeding to Phase 4. (Sub-0.7 means the 10-min wall-clock cap is at risk on H100s even if loss improves.)

### Phase 4 — Training on Spark (Days 6-7)

**Goal:** model trains to lower loss than initialization on a small Spark run. Verify LAO learns something.

**Steps:**
1. Wire up `src/training/loop.py` using the baseline's optimizer/schedule
2. Run 5-min training on Spark at reduced scale (smaller model, smaller batch)
3. Verify loss decreases
4. Verify the zero-init projection (e.g. `K_proj`) has grown from zero (sanity check that LAO is being used). Specifically: the Frobenius norm of the zero-init projection's weights should be meaningfully nonzero by end of training.
5. Run ablation: same training with the zero-init projection frozen at zero (so B remains identically zero throughout). Compare final loss to LAO-enabled run.

**Gate 4:**
- [ ] Training loss decreases by ≥50% in 5 min on Spark
- [ ] Zero-init projection norm at end of training is > 0.01 (LAO is being used)
- [ ] LAO-enabled run has ≤ or < loss than LAO-disabled run on Spark (sign check; don't expect huge gains at small scale, but the sign should be right)

### Phase 5 — Production compression and submission packing (Day 8)

**Goal:** trained model packs into ≤16MB artifact that can be loaded and evaluated end-to-end. Pipeline already proven in Phase 1.5; this phase produces the actual submission artifact.

**Steps:**
1. Take trained LAO model from Phase 4
2. Run quantize → compress → pack pipeline (already implemented in Phase 1.5)
3. Implement unpacking + loading path (eval reads the artifact, runs model)
4. Verify end-to-end: take packed artifact, unpack, run forward pass on FineWeb sample, get valid BPB
5. Verify `train_gpt.py` is self-contained (no imports from `src/`) — run from a clean clone

**Gate 5:**
- [ ] Packed artifact ≤ 16,000,000 bytes
- [ ] End-to-end load + eval works from packed artifact
- [ ] `train_gpt.py` runs from a fresh clone with no src/ dependency
- [ ] BPB on FineWeb sample is finite and within sanity range (< 2.0)

### Phase 5b — Int6 / mixed precision push (Day 8-9, optional but recommended)

**Goal:** push the same architecture to int6 or mixed int5/int6 quantization to free param budget for more capacity.

**Why:** current strong leaderboard entries fit 20M+ params via int6/mixed quant. Int8 default is too conservative for serious record-track ambition. Even for non-record submission, more params = better signs-of-life signal.

**Steps:**
1. Implement int6 quantization (or mixed int5/int6 for embeddings vs MLP)
2. Optionally add QAT hooks (quantization-aware training) — train with simulated quantization noise so weights settle into quantize-friendly distributions
3. Re-run Phase 4 training with new precision target
4. Re-run Phase 5 packing with new quantization
5. Compare BPB at int6 vs int8 — verify int6 doesn't catastrophically degrade quality

**Gate 5b:**
- [ ] Int6 packed artifact ≤ 16,000,000 bytes
- [ ] Int6 BPB ≤ Int8 BPB + 0.02 (acceptable degradation; goal is more params, not worse model)
- [ ] If QAT used, training still completes within budget

### Phase 6 — First scaled run on 8×H100 (Day 9-10)

**Goal:** end-to-end run on real hardware. Produces a scored artifact, a step-matched comparison vs baseline, and a wall-clock-per-step measurement to verify throughput is acceptable on real hardware (Spark numbers don't always predict H100 throughput).

Per OpenAI's repo guidance, the primary metric is *not* "beat SOTA in 10 min." It is "demonstrate LAO produces signal at matched step count vs vanilla baseline." A full 10-min run is the secondary metric.

**Steps:**
1. Set up 8×H100 pod (use grant if available, otherwise eat into the $25 credit carefully)
2. Run **two** training jobs at matched step count (not matched wall-clock):
   - Vanilla baseline (no LAO)
   - LAO-augmented (zero-init output, all else identical)
3. Compare BPB at each step-matched checkpoint.
4. **Measure wall-clock per step** for both runs. Record ratio. This is the H100-validated version of the Phase 3 throughput probe.
5. If signs-of-life are clear AND throughput ratio is acceptable: also run the full 10-min LAO run and record the leaderboard-eligible score.
6. Save all training logs.

**Gate 6:**
- [ ] Step-matched comparison run completes for both vanilla and LAO
- [ ] BPB recorded for both with logs saved
- [ ] Wall-clock per step measured for both; throughput ratio LAO/vanilla recorded
- [ ] If 10-min run attempted: artifact ≤ 16MB, BPB recorded, training completed within wall-clock cap
- [ ] Training logs include LAO output projection norm over time (shows LAO is being learned)

**Decision matrix:**

| LAO BPB vs vanilla (step-matched) | Throughput ratio (LAO/vanilla) | Action |
|---|---|---|
| Measurably lower | ≥ 0.85 | Proceed to Phase 7 tuning; consider 10-min record-track attempt |
| Measurably lower | < 0.85 | Proceed to Phase 7; do NOT attempt record track (won't fit wall-clock); non-record write-up |
| Within noise | any | Phase 8 with honest "marginal results" write-up |
| Higher (LAO is worse) | any | Phase 8 with honest negative-result write-up; explicitly welcomed by challenge guidance |

### Phase 7 — Ablations and tuning (Days 10-13, conditional)

**Goal:** characterize when LAO helps and when it doesn't. Tune for whichever track (record or non-record) the Phase 6 results pointed at.

**Steps (parallel OK, pick based on budget and Phase 6 outcome):**
1. Sweep chunk size c: 16, 32, 64, 128 (K is derived per-batch as ceil(T/c))
2. Sweep LAO param budget (300K, 600K, 1M)
3. Sweep number of causal smoothing steps (0, 1, 2, 3)
4. Add per-layer learnable scaling on top of shared LAO output (per-layer adaptation without per-layer LAO)
5. Try QAT instead of post-hoc quantization (if not already done in Phase 5b)
6. **Post-MVP emission forms** (only if v1 per-token-Q × chunk-K showed signal):
   - Low-rank per-head bias (`U_h V_h^T`, prefix-causal)
   - Content-conditioned ALiBi (`f(|i-j|, content(i), content(j))`)
   - Per-token keys (replace per-chunk K_lao with per-token K_lao)
   - Useful as ablation to isolate whether the per-token-Q × chunk-K structure specifically matters, or any input-conditioned prior helps

Budget-constrained: run ~5-10 variants, ≤10 min each. Total: ~80-100 GPU-min ≈ $30 at $20/hr.

**Gate 7:**
- [ ] Ablation table produced with BPB for each variant + step-matched vanilla baseline
- [ ] Best variant identified, with statistical significance estimate (multiple seeds if budget allows)
- [ ] If targeting record track: best variant beats current SOTA by ≥0.005 nats with p<0.01 across 3+ seeds (almost certainly out of reach for v1; this is the honest bar)

### Phase 8 — Write-up and submission (Days 14-16)

**Goal:** non-record PR submitted with a real, honest write-up. Optionally a record-track PR if Phase 7 ablations actually beat current SOTA.

**Steps:**
1. Write `records/track_non_record_16mb/lao_v1/README.md` (the **canonical submission doc** per the official checklist):
   - Motivation: why priors + attention at 16MB; the parameter-constrained regime inverts the bitter lesson
   - Origin story: started from the diffusion-shapes-attention intuition (text diffusion is on OpenAI's explicit Requests for PRs list, this is honest framing not overclaim); formalized via two LLM reviews into "tiny module emitting per-token causal queries against completed-chunk keys, exact attention sharpens"
   - Architecture: the prefix-causal per-token-Q × completed-chunk-K LAO + zero-init projection + factored-bias-into-attention. Diagrams.
   - **Stated limitations of v1 (front-load, don't bury):**
     - v1 doesn't computationally narrow attention; total cost is still O(T²) for attention, plus O(T·K·d_kq) for LAO bias. Tests "better statistical guidance per parameter," not "cheaper search."
     - v1 is per-token query-conditioned but chunk-granularity on the key side. Token `i` gets its own query but candidate keys are coarse summaries of completed chunks, not per-token. Per-token keys are post-MVP.
     - v1 contributes no bias to within-chunk attention; that's exact QK^T's job.
     - One-step gradient warmup: only the zero-init projection (e.g. `K_proj`) updates on step 1; full end-to-end training from step 2.
   - Related work and honest positioning: ALiBi, CABLE, Synthesizer, Routing Transformer, Deformable DETR, DSA, SEA, GOAT, MTA. State clearly what's same and what's different.
   - Results: step-matched comparison (LAO vs vanilla baseline at same step count), with whatever ablations Phase 7 produced. Don't hide negative results; they're the most informative.
   - Discussion: what worked, what didn't, what the causality contract cost in implementation complexity, what the rejected static-`s` design taught us, what would need to change for record-track competitiveness
   - Reproduction instructions
2. Generate the required `submission.json`: name, GitHub ID, val_bpb, model size, training time, etc. (see existing entries in records/ for the schema)
3. If `train_gpt.py` imports anything beyond what's in the baseline `requirements.txt`, add a `requirements.txt` to the submission folder with the additional pinned dependencies.
4. Save training logs from multiple runs (averaging across seeds is expected, even for non-record submissions)
5. Polish `train_gpt.py` — this is what gets read by reviewers. Comments, structure, clarity matter. Remember: code is counted as **raw UTF-8 bytes**, not compressed bytes.
6. (Optional) Add a supplementary `writeup.md` for longer-form reflection or ablation tables that don't fit cleanly in README.md. Not required by the official checklist.
7. Open PR to openai/parameter-golf following their submission template
8. Post in their Discord in #parameter-golf-discussions with a short summary
9. **Conditional:** if Phase 7 produced a variant that beats the live current SOTA by ≥0.005 nats with p<0.01: also submit to `records/track_10min_16mb/lao_v1/`. Otherwise don't, it'll just get rejected and waste reviewer time.

**Gate 8:**
- [ ] Non-record PR opened with all required files per official checklist (`train_gpt.py`, `training_log.txt`, `submission.json`, `README.md`, plus `requirements.txt` if any non-baseline deps). Optional: `writeup.md` supplement, `final_model.int8.ptz`.
- [ ] README.md is honest, specific, cites the convergent literature, doesn't overclaim novelty
- [ ] Reproduction instructions verified by running from a clean clone (with only `requirements.txt` deps installed)
- [ ] Submission.json validates against the schema used by other records/ entries
- [ ] Total artifact size verified: raw UTF-8 code bytes + compressed weight bytes ≤ 16,000,000
- [ ] If applicable: record-track PR opened with statistical significance evidence

---

## Ablation matrix (for Phase 7)

All v1 variants use prefix-causal per-token-Q × completed-chunk-K emission, zero-init projection (K_proj by convention), shared LAO across layers (unless noted). Chunk size `c` is the v1 hyperparameter; K is derived per-batch as `ceil(T/c)`.

| Variant | c (chunk size) | Smoothing | Pooling | Quantization | Per-layer scale | Notes |
|---------|----------------|-----------|---------|--------------|-----------------|-------|
| Baseline | - | - | - | int8 post-hoc | - | control: vanilla transformer |
| LAO-c64 | 64 | 1 | running mean | int8 post-hoc | no | v1 reference config |
| LAO-c128 | 128 | 1 | running mean | int8 post-hoc | no | coarser (fewer, larger chunks) |
| LAO-c32 | 32 | 1 | running mean | int8 post-hoc | no | finer (more, smaller chunks) |
| LAO-c16 | 16 | 1 | running mean | int8 post-hoc | no | very fine, watch K growth at long T |
| LAO-Smooth0 | 64 | 0 | running mean | int8 post-hoc | no | no smoothing |
| LAO-Smooth3 | 64 | 3 | running mean | int8 post-hoc | no | aggressive smoothing |
| LAO-PoolConv | 64 | 1 | causal conv | int8 post-hoc | no | learned pooling |
| LAO-c64-QAT | 64 | 1 | running mean | int8 QAT | no | quantization-aware |
| LAO-c64-Int6 | 64 | 1 | running mean | int6 post-hoc | no | stretched precision |
| LAO-c64-PerLayer | 64 | 1 | running mean | int8 post-hoc | yes | per-layer scaling on shared LAO |

**Post-MVP variants (only if v1 shows signal):**

| Variant | Form | Notes |
|---------|------|-------|
| LAO-LowRank | low-rank `U V^T`, prefix-causal, r=8 | Option A from earlier draft |
| LAO-CondALiBi | content-conditioned distance bias | Option C; closest to existing named work |

---

## Testing strategy

Keep it simple. This is a research prototype, not a product.

**Unit tests (`tests/unit/`):**
- LAO module: shapes, no NaN, gradient flow, param count, zero-init produces zero output
- LAO causality: prefix-causality contract via suffix-randomization test (gold standard, non-negotiable)
- Attention: factored-bias consumption, gradient flow
- Model: forward pass, loss finite, **zero-init equivalence to vanilla transformer** at initialization
- Quantization: round-trip tolerance

**Contract tests (`tests/contract/`):**
- Artifact size ≤ 16MB
- Compression pipeline round-trip on baseline AND LAO model

**Smoke tests (`tests/smoke/`):**
- 1-min training on Spark: loss decreases

No need for integration, e2e, or elaborate fixtures. If a unit test fails, debugging is cheap.

---

## Stretch goals (only if time permits after Phase 8)

1. **Distillation auxiliary loss:** compute dense attention on a small subset of batches as a teacher signal for LAO
2. **Retrieval-augmented LAO:** LAO produces priors over retrieved anchors, not just local chunks
3. **Specialized heads:** v1 already has per-head Q/K projections in LAO. Stretch: explicitly bias different heads toward different ranges (e.g. half the heads get local-only LAO bias, half get long-range-only) via head-specific masking or distance kernels
4. **Per-token keys:** replace completed-chunk K with per-token K for finer-grained attention candidates. Trades O(T·K·d_kq) for O(T²·d_kq) bias compute; only worth it if v1's chunk-granularity-key behavior is shown to be a bottleneck
5. **Multi-step refinement:** 2-3 iterative passes of LAO + attention where each refines the other

These are notes for future work in the write-up. Don't build them unless the base version is solid and time remains.

---

## Risks and mitigations

| Risk | Likelihood | Mitigation |
|------|-----------|------------|
| Causality bug in LAO inflates results | Medium-High | Causality test in Phase 2 is the gold-standard guard; any change that breaks it is reverted. Without this test, future-token leakage looks like genuine improvement. |
| LAO breaks fused attention kernels (FlashAttention etc.), throughput collapses | Medium-High | Throughput probe in Phase 3 (Spark) and Phase 6 (H100) gates this. If LAO/vanilla < 0.7, investigate before training. Options: use bias-supporting FlashAttention variant, restructure where LAO bias is applied, or accept the hit and target only non-record / unlimited compute track. |
| LAO adds params but no capability | Medium | Zero-init equivalence test catches this at init; step-matched comparison in Phase 6 catches it after training. Fall back to non-record write-up framing as honest negative result. |
| Compression pipeline breaks late | Medium | Phase 1.5 tests pipeline on baseline before LAO; Phase 3 re-runs round-trip on LAO-augmented model. Catches issues 5+ days earlier than original spec. |
| 10-min wall-clock too tight for LAO to learn | Medium | Per OpenAI guidance, "ignore step times early on." Phase 6 runs step-matched not wall-clock-matched. Wall-clock concerns are deferred to Phase 7+. |
| Spark underestimates H100 dynamics (incl. throughput) | Low-Medium | Reserve grant budget for H100 smoke tests before final run; don't trust Spark numbers as predictive. Phase 6 explicitly re-measures throughput on H100. |
| No compute grant | Medium | Non-record track allows unlimited compute. Use Spark for everything; submit to non-record unlimited-compute leaderboard. $25 RunPod credit reserved for one validation H100 run. |
| Idea is already published under another name | Medium | Write-up positions honestly against the convergent cluster (Synthesizer, ALiBi, CABLE, DSA, SEA, GOAT, MTA). The novelty claim is narrow: prefix-causal per-token-query × completed-chunk-key prior with zero-init equivalence to vanilla, in the parameter-constrained regime. |
| Naive baseline beat by LAO but current SOTA is far away | High | Don't submit to record track. Non-record is the right home. Beating baseline ≠ leaderboard-eligible per challenge rules. Always check the live leaderboard before deciding. |
| Deadline slip | Medium | Cut Phase 7 ablations aggressively. Ship a Phase 6 step-matched comparison + Phase 8 write-up first; ablations are upside. |

---

## What success looks like

**Minimum (target this first):** a working non-record submission with:
- Honest, specific write-up positioning LAO against the related work cluster
- Step-matched comparison (LAO vs vanilla baseline) with logs
- Causality contract verified by passing test in the codebase
- Reproducible from a clean clone

This demonstrates research taste, mechanical specificity, intellectual humility, and the ability to take a fuzzy intuition through to a tested implementation. Hireable signal even if LAO doesn't beat the vanilla baseline. Honest negative results with mechanistic analysis are explicitly welcomed by the challenge rules.

**Better:** above + LAO measurably beats the step-matched vanilla baseline on at least one v1 configuration, with multi-seed evidence. Shows the orientation-prior framing has legs in the parameter-constrained regime.

**Best:** above + at least one ablation variant beats the live current SOTA by ≥0.005 nats with p<0.01 across multiple seeds. Submitted to record track as well as non-record. Publication-worthy.

**Realistic expectation:** minimum is achievable with available compute and time. "Better" is plausible if LAO has any signal at all. "Best" is unlikely for a v1 architecture against a leaderboard that's been tuned for weeks by experienced practitioners — don't optimize for this outcome, but don't refuse it if Phase 7 ablations point that way.

Target the minimum first. Everything else is upside.
