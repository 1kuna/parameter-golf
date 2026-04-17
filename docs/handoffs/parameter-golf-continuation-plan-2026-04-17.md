# Parameter Golf Continuation Plan (Locked, Reviewed)

Date: 2026-04-17  
Status: Finalized post-review (2 rounds)  
Challenge ends: 2026-04-30 (13 days)

## Context

First month of the challenge was spent on an autoregressive-compatible embodiment of a diffusion-shaped attention intuition. Arc: LAO → CCM/CAM/CRM/CRS → CMOD. CMOD was the strongest Spark-screened candidate; it diverged on the official 8xH100 lane. Full postmortem in `parameter-golf-lao-postmortem-20260417.md`.

External review (GPT Pro) made direction calls from literature and PR research across two review rounds. This document reflects those calls locked in.

Compute: $15 remaining of original $25 OpenAI grant. Additional grant requested today. Local hardware: M4 Max MacBook Pro (64 GB), DGX Spark (128 GB). 8xH100 via RunPod on grant.

## Goals

Two lanes in parallel through April 30.

1. **Record lane:** competitive submission to the adaptive-compression sub-track via a statistical mixer layered on a legally-trained neural base. Not competing with the ~1.057 pure-neural frontier; competing where real margins exist (adaptive-compression submissions reach ~0.44 BPB).
2. **Non-record lane:** parameter-constrained MDLM (masked diffusion language model) targeting ≤16MB final artifact. Honors the original iterative-refinement intuition. Unlimited compute, rigorous bits-per-byte via ELBO.

---

## Record Lane: BackoffNgramMixer on Trained Neural Base

### What it is

A causal, full-vocab-normalized mixture over probability distributions, updated only after scoring each chunk. The neural base model (legally trained from scratch, same as any record submission) acts as one expert; n-gram orders 2–9 act as statistical experts. Mixer combines them with **fixed global backoff weights for v1**. Held-out tuned scalar mixing is a follow-up; **no learned/router-style mixer in v1**.

### Normalization clarification (important for implementation)

Full-vocab *normalization* is mathematically required, not dense runtime materialization. Implement the backoff chain with implicit full-vocab renormalization at each order transition. Terminal fallback is the **neural base distribution**, not an ad-hoc epsilon smear over the full vocab. Expressing distributions as sparse counts + smoothing + backoff is fine as long as the resulting mixed distribution is exactly normalized over the full vocab.

### Frozen-checkpoint semantics (distinguish carefully)

Two different uses of "frozen checkpoint" in this plan:

- **Local screening:** use a cached trained checkpoint as a fixed neural base for rapid mixer iteration. This is a development efficiency tool. No compute spent re-training while sweeping mixer configs.
- **Final submission:** the record submission is a complete legal training pipeline. The base model trains from scratch in the 10-minute lane. Mixer-on vs mixer-off is compared on the same base for the improvement-threshold claim. The screening checkpoint is not the submission checkpoint; it's a proxy to make iteration cheap.

### Hard constraints (per issue #1017)

- **Causal only.** No future-aware cache state.
- **Score-first, update-after.** All expert statistics derived from tokens already graded.
- **Full-vocab normalized output distribution.** No "entropy experts" that aren't distributions.
- **Exact byte accounting.** No approximate bytes/token denominators.

Any violation = submission invalid. These are legality kill switches.

### Workstreams and dependencies

Work is organized as named workstreams with explicit dependencies, not sequential phases. Run anything in parallel when its inputs are met.

- **[Research]** Read issue #1017 adaptive-compression rules, PR #1493 (merged 1.0810 baseline), PR #1693 (live 1.05733 frontier) to identify the right neural-base integration point for the mixer. Skip CTW entirely (issue #140: depth-4 CTW was 0.005 BPB worse + 46-minute eval). No dependencies. Blocks [Implementation].
- **[Implementation]** BackoffNgramMixer. Full-vocab normalized output via backoff-chain renormalization with neural-base terminal fallback. Causal, score-first enforced in code. Fixed global backoff weights (no learned mixing). Legality unit tests: no future peeking, exact byte accounting, normalization invariants. Depends on [Research]. Blocks [Screening].
- **[Screening]** (~free, local compute) Run mixer against a cached trained base on a canonical validation slice. Sweep order counts (2–9) and backoff schedules. Produce delta curve. Depends on [Implementation]. Gate: demonstrated positive delta on the slice. Blocks [Training].
- **[Training]** (8xH100, ~$4) Full official-lane run: neural base trained from scratch + mixer on. Depends on [Screening] gate clearing. Gate: val_bpb clears improvement threshold vs adaptive-compression sub-track baseline.
- **[Replication]** (8xH100, ~$4) Second-seed confirmation run. Depends on [Training]. Gate: effect replicates within significance.
- **[Submission]** PR write-up. Depends on [Replication].

### Kill switches (fire before dependent work)

- [Implementation] legality audit fails → lane dies, no [Screening].
- [Screening] canonical-slice delta is flat or negative → lane dies, no 8xH100 compute.

### Budget

- [Research], [Implementation], [Screening]: effectively free.
- [Training] + [Replication]: ~$8–12 combined.
- Record lane total: under $15.

### Today's next action

Wire the BackoffNgramMixer skeleton into eval path against a cached trained base. Start with orders 2–4, fixed backoff weights, full-vocab normalization with neural-base terminal fallback, score-first discipline enforced. Legality unit tests before anything else.

---

## Non-record Lane: MDLM Targeting ≤16MB

### What it is

Masked discrete Diffusion Language Model (MDLM, Lou et al. 2024, NeurIPS). Absorbing-state forward process, encoder-only denoiser trained with Rao-Blackwellized ELBO via (SUBS)titution parameterization, collapsing to a masked-LM-style loss. Proven in the repo: PR #1106 hit val_var_bpb 1.1465 at 33M params (first diffusion to beat the 1.2244 AR baseline); PR #1241 pushed to 0.9901 with EOS anchoring and shard rotation.

### Configuration (locked)

- **Objective:** MDLM with Rao-Blackwellized ELBO, (SUBS) parameterization.
- **Noise:** log-linear schedule.
- **Conditioning:** AdaLN timestep conditioning.
- **Training details:** frozen visible-token logits (visible tokens don't get loss gradient); antithetic time sampling for variance reduction; continuous-time training.

### Model shape (locked starting config — not a byte budget)

- **Layers:** 11
- **Width:** 512
- **MLP multiple:** 3.5x (so MLP hidden dim 1792)
- **Attention heads:** 8 (64-dim per head; PR #1241 found performance flat across 2–32 heads at fixed width)
- **Embeddings:** tied input/output

This is the starting *model shape*, not a locked final artifact size. Final byte size is a measured outcome of quantization + packing + zstd in Phase 3, not an input assumption. PR #1106 fit ~33M params into 12.9 MB via aggressive quant + compression; a similar recipe (int4/int5 + zstd based on repo precedent where "int6+zstd is near-optimal for this arch" per issue #140) is the likely path. Actual quantization choice is a Phase 2/3 decision after measuring.

### Tokenizer spec (locked)

- **Vocab size: 1024 total** (including specials, not 1024 + specials).
- **Specials:** `BOS=0`, `PAD=1`, `EOS=2`, `MASK=3`.
- **Learned BPE pieces:** 1020.
- **Byte fallback:** enabled (SentencePiece byte-fallback mode).
- **EOS:** part of the learned vocab, always unmasked during training (document-boundary anchor per GPT Pro spec).
- **Cross-check before implementation:** verify this matches the SP1024 tokenizer convention used by the parameter-golf baseline and by PR #1106. If #1106's tokenizer differs, align to #1106 to preserve reproducibility in Phase 2.

### Param allocation (starting estimates)

- Embeddings + output head (tied, 1024 × 512): ~0.5M params
- Trunk (11L × 512 × 3.5x MLP): ~31M params
- Timestep/noise conditioning + PAD/MASK/EOS plumbing: <1M params
- **Total starting param count: ~32M**
- **Byte size after quant + zstd: measured, not assumed. Target ≤16 MB as the hard constraint.**

Do not spend budget on BigramHash or LeakyReLU² (PR #1106 found those AR tricks don't transfer to MDLM). Spend on width, MLP capacity, and MDLM-specific conditioning.

### Scoring: val_var_bpb with exact byte LUTs

Report the discrete absorbing-mask ELBO in bits per byte, labeled as `val_var_bpb`. Not `val_bpb`.

- Compute with exact SentencePiece byte LUTs: account for `▁` markers, byte-fallback tokens, zero-byte boundary/control tokens (BOS, PAD, EOS, MASK).
- Do not hardcode 4.3 bytes/token or any other constant denominator.
- Label explicitly as an upper bound on negative log-likelihood.
- Do not claim cross-family comparability to AR sliding-window NLL.

The evaluator is part of the method. **Scorer is locked before any serious training compute.** Non-negotiable.

Discord sanity check on the BPB approach is welcome but **not in the critical path** — do not block on it.

### Inference / evaluation step counts

- Continuous-time training, so evaluation is a discretization choice.
- val_var_bpb reporting: 128-step Riemann discretization. Use 64 for iteration. 256 only if the final number is close and estimator tightness matters.
- Sampling: start at 32 denoising steps. Cap first sweep at 64.

### Workstreams and dependencies

Work is organized as named workstreams with explicit dependencies, not sequential phases. Run anything in parallel when its inputs are met.

- **[Research]** Read PR #1106 and PR #1241 end to end. Read Lou et al. 2024 MDLM paper. Read D3PM (Austin 2021). No dependencies. Blocks [Design].
- **[Design]** 16MB design doc. Concrete scorer spec. Tokenizer spec cross-checked against repo baselines and PR #1106. Config file skeleton. Verify non-record rules on test-time inference compute cap. Depends on [Research]. Blocks [Scorer] and [Prototype].
- **[Scorer]** Implement `val_var_bpb` with exact SentencePiece byte LUTs. Verify against a known reference output (e.g. kuleshov-group/mdlm checkpoint logits on a small slice). Depends on [Design]. Blocks [Reproduction] and [Full Training].
- **[Prototype]** (M4 Max with MLX) Tiny-config training loop. Goal: loss decreases, scorer produces sensible numbers on a trivial slice. Depends on [Design]. Can run in parallel with [Scorer].
- **[Reproduction]** (DGX Spark or ~$5–15 cheap H100) Scale to real 11L×512 config. Goal: reproduce PR #1106's val_var_bpb 1.1465 neighborhood. **Starts the moment [Scorer] is verified and [Prototype] works**, not on a calendar boundary. Depends on [Scorer] + [Prototype]. Blocks [Full Training].
- **[Full Training]** (8xH100, ~$60–120) Full-budget training at 16MB final config, including quant + pack measurement. Depends on [Reproduction]. Goal: submission-worthy val_var_bpb and measured artifact ≤16 MB.
- **[Ablations]** (8xH100, ~$60–120) Noise schedule, step-count sweep, EOS anchoring. Can partially parallel [Full Training] once first run shows signal. Conditional on [Full Training] delta.
- **[Submission]** Non-record PR write-up. Depends on [Full Training] and (if useful) [Ablations].

### Kill switches (fire before dependent work)

- [Scorer] cannot be verified against reference → lane dies, no [Reproduction] or [Full Training].
- [Reproduction] fails to hit PR #1106's neighborhood → implementation broken, stop before [Full Training].

### Budget

- [Research], [Design], [Scorer], [Prototype]: effectively free.
- [Reproduction]: $5–15.
- [Full Training]: 20–40 H100-hours ≈ $60–120.
- [Ablations] + replication: $100–200.
- Non-record lane total estimate: ~$200–400, conditional on grant approval. May come in lower.

### Today's next action (parallel with record lane [Research])

Read PR #1106 end to end. Read Lou et al. 2024 MDLM paper. Read D3PM. Do not write any MDLM code yet — that starts after [Research] completes.

---

## Cross-Lane Execution

### Parallelism map

Both lanes share no compute dependencies. Run concurrently wherever possible:

- Record [Research] and Non-record [Research] run simultaneously — different mental contexts, same reading discipline.
- Record [Implementation] concurrent with Non-record [Design].
- Record [Screening] (free local compute) concurrent with Non-record [Scorer] + [Prototype].
- When Record [Training] fires on 8xH100, Non-record should already be in [Reproduction] or early [Full Training].

### Compute split over time

Early: ~70% record / ~30% non-record — record workstreams are cheap and dependency-chained; non-record time is reading and scorer work.  
Mid: rebalance to ~50/50 once record hits [Training] and non-record hits [Reproduction].  
Late: whichever lane is still alive and promising gets the remaining compute.

### Rebalancing triggers

- Record lane dies ([Implementation] legality failure or [Screening] flat/negative delta) → remaining compute shifts to non-record.
- Non-record lane dies ([Scorer] verification failure or [Reproduction] failure) → record lane absorbs remaining compute.
- Both alive → proceed both.

### Calendar reference (informational, not gating)

Challenge ends April 30. As of today (April 17), that's 13 days. The workstream structure is the actual constraint — calendar weeks are a sanity check, not a gate.

---

## Key Files and References

- Postmortem: `parameter-golf-lao-postmortem-20260417.md`
- Original LAO spec: `/Users/zach/Documents/Git/parameter-golf/lao_prototype_spec.md`
- Record lane reference PRs: openai/parameter-golf #1493 (merged 1.0810), #1693 (live 1.05733), issue #1017 (adaptive-compression rules), issue #140 (technique analysis)
- Non-record lane reference PRs: openai/parameter-golf #1106 (first MDLM, 1.1465 @ 33M, 12.9 MB), #1241 (improved MDLM, 0.9901)
- MDLM reference implementation: github.com/kuleshov-group/mdlm
- MDLM paper: Lou et al. 2024 (NeurIPS), "Simple and Effective Masked Diffusion Language Model"
- D3PM foundational paper: Austin et al. 2021

---

## Immediate First Actions

**Tomorrow morning (parallel):**
1. Record lane: wire BackoffNgramMixer skeleton into eval against a cached trained base. Fixed backoff weights. Legality unit tests pass before anything else.
2. Non-record lane: read PR #1106, PR #1241, Lou et al. 2024 MDLM paper, D3PM paper. No MDLM code written yet.

**Before any serious compute:**
- Record: mixer legality unit-tested (no future peeking, exact byte accounting, full-vocab normalized output via implicit backoff-chain renormalization with neural-base terminal fallback).
- Non-record: `val_var_bpb` scorer implemented and verified against a known reference.

---

End of plan.
