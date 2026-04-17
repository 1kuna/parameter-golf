# Parameter Golf LAO / Memory-Family Postmortem

Date: 2026-04-17
Repo: `/Users/zach/Documents/Git/parameter-golf`
Branch: `codex/lao-prototype`

## TL;DR

The original idea was `LAO` ("Learned Attention Orienter"): a cheap input-conditioned prior over attention that was supposed to help a tiny model use its parameters more effectively. We implemented it carefully, kept causality exact, carried it through local tests, Apple Silicon sanity checks, Spark, custom-op/native-kernel work, and finally parked it because it never beat the relevant baselines cleanly enough for this use-case.

We then tried a sequence of nearby pivots that preserved the same intuition in different forms:

- completed-chunk memory (`CCM`)
- attention-integrated completed-chunk memory (`CAM`)
- recurrent completed-chunk memory/state (`CRM`, `CRS`)
- chunk-conditioned MLP modulation (`CMOD`)

`CMOD` was the strongest screened post-LAO candidate on Spark, but it failed badly on the real official `8xH100` 10-minute lane. So as of now:

- `LAO v1`: parked as negative/inconclusive for this repo/use-case
- `CCM`/`CAM`/`CRM`/`CRS`: parked as technically viable but not winners
- `CMOD`: parked as non-promoted after failing the official `8xH100` run

The core intuition may still be worth pursuing, but the exact forms we tried did not earn their keep.

---

## Original Thesis

The origin was a "diffusion-shaped attention" intuition. That got sharpened into a concrete proposal:

- keep exact attention
- add a tiny learned prior over attention
- let the prior orient attention cheaply, then let exact attention sharpen it

This became `LAO`: an additive pre-softmax attention bias, emitted from a shared module and computed in a factored form.

The spec version of the idea is in:

- `/Users/zach/Documents/Git/parameter-golf/lao_prototype_spec.md`

Key intended properties:

- exact prefix causality
- zero-init equivalence to the vanilla baseline
- shared module across layers
- no dense `(T,T)` bias materialization in production paths

---

## High-Level Chronology

1. Archive prior leaderboard-search work and reset onto a clean LAO branch.
2. Implement exact `LAO v1` locally with strong causality and init-equivalence tests.
3. Integrate LAO into `train_gpt.py` and the MLX local path.
4. Run Spark canaries; hit throughput and compile issues.
5. Build compact-`G` references, custom-op scaffolding, CPU/CUDA native paths, and hybrid backward logic.
6. Stabilize exact-v1 enough to judge it fairly.
7. Conclude exact-v1 LAO still does not beat the baseline on the relevant lane.
8. Pivot into completed-chunk-memory family (`CCM`, `CAM`, `CRM`, `CRS`).
9. Pivot again into `CMOD` (chunk-conditioned MLP modulation).
10. Screen `CMOD` positively on Spark.
11. Validate infra on real `1xH100` and `8xH100`.
12. Run official wallclock-limited `8xH100` `CMOD`; it diverges badly and gets parked.

---

## Architecture Attempts

## 1. LAO v1 (original idea)

### Mechanism

Shared LAO module emits:

- per-token `Q_lao`
- per-completed-chunk `K_lao`
- chunk metadata

Attention consumes:

- normal `QK^T / sqrt(d)`
- plus LAO additive bias for cross-chunk pairs only

Important design choices:

- exact prefix causality
- chunk summaries only for completed chunks
- zero-init equivalence via zero-init on the LAO `K_proj`
- no within-chunk LAO bias in v1

### What we built

- `src/lao/`
- `train_gpt.py` integration behind env flags
- local tests for:
  - prefix causality
  - zero-init equivalence
  - explicit-vs-factored equivalence
  - gradient warmup behavior
- MLX local mirror path
- compact chunk-score (`G=[B,H,T,C]`) exact oracle
- opaque PyTorch custom op
- CPU C++ extension
- naive CUDA extension
- later warp-specialized CUDA forward kernel
- hybrid CUDA backward strategy

### What went wrong

#### A. Kernel / systems fit was poor

The obvious implementation path fought efficient attention kernels.

Problems encountered:

- SDPA `attn_mask` path did not backprop the additive LAO bias the way we needed
- explicit-logits path hurt throughput badly
- early compile path was unstable
- `flex_attention` / Triton route failed in backward
- advertised FLASH backend was unavailable/failed on the current stack

Net result: the mechanism was much harder to express efficiently than hoped.

#### B. The signal was too indirect

LAO mostly says:

- "this earlier chunk seems worth looking at"

It does **not** carry rich content from that chunk. That means:

- it is a coarse routing signal
- not a real memory
- not token-level retrieval

Baseline attention already knows how to attend backward. LAO adds a chunk-level steering signal, but that steering signal turned out to be too blunt relative to its cost.

#### C. It woke up late and never paid off enough

By design:

- LAO is exactly zero at init
- because of zero-init and the backbone’s own zero-init behavior, useful gradients arrive with a warmup delay

That by itself is not fatal. But in our runs:

- LAO never showed the hoped-for "slow start, then hockey-stick payoff"
- once stabilized, it was still slightly behind the best relevant baselines
- when pushed harder, it could destabilize or remain too slow

### Representative results

#### Spark / moderate compiled exact-v1

Best stabilized exact-v1 result found:

- explicit LAO
- `LAO_D_LAO=64`
- `LAO_SCORE_ALPHA=1.0`
- `LAO_BIAS_SOFTCAP=4`
- `final_int8_zlib_roundtrip_exact val_bpb: 2.18221975`
- `step_avg: 59.05ms`

Matched baseline on the same lane:

- `final_int8_zlib_roundtrip_exact val_bpb: 2.16919295`
- `step_avg: 33.10ms`

Follow-up structural sweep:

- `LAO_CHUNK_SIZE=16`, `softcap=4` -> `2.19267559`
- `LAO_CHUNK_SIZE=16`, `softcap=6` -> `2.18870665`

Neither beat the baseline.

### Final read on LAO

`LAO v1` was not a catastrophic dead end. It was:

- mathematically correct
- causally correct
- eventually compile-capable
- eventually stable enough to judge

But it still ended up:

- slower
- harder to kernelize
- and not better enough (or at all) on the relevant task

Status: parked as negative/inconclusive for this repo/use-case.

---

## 2. CCM (Completed-Chunk Memory)

### Mechanism

Each completed chunk emits one memory K/V token.
Later tokens attend only to prior chunk memories.
Branch output is injected through a zero-init output projection.

### Why we tried it

This preserves the intuition "later tokens should get help from completed earlier chunks" but avoids LAO’s exact score-bias formulation.

### Results

Three-seed matched compiled `2000`-step lane:

- baseline average: `2.16800422`
- pivot average: `2.16818621`
- delta: `+0.00018199` bpb for the pivot

That is basically near-baseline / tied-to-slightly-worse.

### Follow-up

Single-slot `CCM_D_MEM=64` improved the ceiling on one seed:

- seed `1337`: `2.16388017` vs baseline `2.16919295`

But failed to replicate:

- seed `1340`: `2.17467362` vs baseline `2.17132917`
- later fresh seed `1341`: `2.17515700` vs baseline `2.16944768`

### Final read

`CCM` was the closest near-win in this family, but never became a clear replicated winner.

Status: parked.

---

## 3. Multi-slot CCM

### Mechanism

Generalize from one memory slot per chunk to multiple slots per chunk.

### Why we tried it

Obvious hypothesis: one slot per chunk may be too severe an information bottleneck.

### Results

First selectors were materially worse:

- `slots=2`: `2.47546538`
- `slots=4`: `2.48893652`

### Final read

The first pass did not support "more slots fixes CCM."

Status: parked.

---

## 4. CAM (Completed-Chunk Attention Memory)

### Mechanism

Memory is integrated more directly into attention rather than through the simpler CCM branch.

### Results on matched compiled short probe

Baseline probe:

- `2.64415552` bpb
- `41.34ms/step`

CAM:

- `chunk32 slots1`: `2.65039314`, `54.44ms/step`
- `chunk32 slots2`: `2.65767310`, `56.70ms/step`
- `alpha=0.5`: `2.64902349`, `54.14ms/step`

### Final read

Technically healthy, but slower and worse.

Status: parked.

---

## 5. CRM / CRS (recurrent completed-chunk variants)

### CRM

Completed chunks update a recurrent state sequence.
Tokens attend over prior recurrent states.

### CRS

Completed chunks update a recurrent state sequence.
Each token gets only the immediately previous completed recurrent state through a zero-init residual projection.

### Why we tried them

Try a recurrent/stateful version of the completed-chunk idea without going back to LAO’s score-bias formulation.

### Results on matched compiled short probe

- `CRM chunk32 d64`: `2.66115912`, `73.94ms/step`
- `CRS chunk32`: `2.65034999`, `71.36ms/step`

Baseline probe:

- `2.64415552`, `41.34ms/step`

### Final read

Both are viable from a systems perspective, neither is competitive on this lane.

Status: parked.

---

## 6. CMOD (chunk-conditioned MLP modulation)

### Mechanism

Completed chunks build a recurrent chunk-state sequence.
That state modulates the token MLP input through a zero-init `(scale, shift)` projection.

This is cheaper than extra memory attention and preserves:

- completed-chunk causality
- zero-init equivalence
- the idea that earlier completed chunks should bias later computation

### Why we tried it

This was the "cheaper state-injection" pivot after multiple memory-attention variants underperformed.

### Spark results

This was the strongest screened post-LAO candidate.

Three-seed matched compiled `2000`-step screen:

Baseline:

- `1337`: `2.05452102`
- `1338`: `2.05137990`
- `1339`: `2.05330882`
- average: `2.05306991`

Full `CMOD` (`CMOD_RECURRENCE_TYPE=gru`):

- `1337`: `2.05099678`
- `1338`: `2.05089594`
- `1339`: `2.04462280`
- average: `2.04883851`

Delta:

- `-0.00423140` bpb for full `CMOD`

Cheaper follow-up:

- `CMOD_RECURRENCE_TYPE=input_only`
- looked promising on one seed
- failed matched replicate

So the Spark conclusion was:

- full `CMOD` is the best screened candidate
- cheaper `input_only` version is parked

### Official `8xH100` results

#### What passed

`1xH100` preflight:

- compiled baseline smoke completed cleanly

`8xH100` preflight:

- compiled baseline `1gpu`, baseline `8gpu`, and `CMOD` `8gpu` all completed cleanly

Tiny `8xH100` compiled smoke:

- baseline `8gpu`: `val_bpb=5.76144372`, `step_avg=5740.70ms`
- `CMOD` `8gpu`: `val_bpb=5.72825160`, `step_avg=11372.67ms`

That is directionally positive but almost `2x` slower.

#### Official wallclock-limited run

We then ran the proper official-lane config:

- default repo official shape from `train_gpt.py` / `README.md`
- `USE_CMOD=1`
- `CMOD_CHUNK_SIZE=32`
- `CMOD_RECURRENCE_TYPE=gru`
- default `MAX_WALLCLOCK_SECONDS=600`

Observed:

- `step:1000/20000 val_bpb:1.9703`
- `step:2000/20000 val_bpb:3.6064`
- `step:2600/20000 train_loss:4.9338 ... cmod_proj_norm:169.395844`

This was manually stopped because the instability was obvious.

### What went wrong

Unlike LAO, `CMOD` got through infra and preflight cleanly. It failed for a different reason:

- under the real official training shape, the modulation branch blew up
- `cmod_proj_norm` kept exploding
- the run degraded rather than improving

So `CMOD` passed the "can this mechanism run on real hardware?" question and failed the "does it actually work in the official regime?" question.

### Final read

`CMOD` is the strongest post-LAO pivot we tried, but it still failed promotion on the official lane.

Status: parked.

---

## Major Systems / Infra Problems Encountered

## 1. LAO vs fused attention

The central LAO systems problem was always:

- exact additive attention bias is awkward for fused kernels

Symptoms:

- SDPA mask path was not enough
- explicit logits path hurt throughput
- flex-attention route failed on current stack
- even when correctness was solved, speed remained a problem

## 2. Compile / backend instability

We had real backend-level issues:

- compile instability in LAO path
- mixed-precision / flex-attention backward issues
- FLASH backend path unavailable or broken on the current stack

## 3. Spark / RunPod environment quirks

On Spark:

- container/toolchain/header issues had to be fixed
- custom-op/native path needed explicit work

On RunPod:

- `ssh.runpod.io` behaved like a terminal tunnel, not full SSH
- `scp` / `sftp` / noninteractive transfer path was unusable in practice
- the right lesson is: use **public IP + exposed TCP SSH + rsync**

---

## Why We Pivoted When We Did

## Why LAO -> CCM family

Because once exact-v1 LAO was finally fair enough to judge, it still looked:

- too slow
- too awkward for kernels
- too weak relative to cost

So we kept the intuition ("later tokens should get help from completed earlier chunks") and changed the mechanism.

## Why CCM family -> CMOD

Because `CCM`, `CAM`, `CRM`, and `CRS` were all technically viable but mostly:

- slower than baseline
- slightly worse than baseline
- or near-baseline without a clear win

`CMOD` was the next cheap state-injection attempt rather than another attention-heavy memory branch.

## Why CMOD got the H100 slot

Because it was the first post-LAO memory-like branch with a credible replicated positive Spark screen.

That is exactly what H100 confirmation time is for:

- not blind exploration
- but confirming the strongest screened candidate on the real lane

It failed that confirmation.

---

## What We Actually Learned

## 1. The core intuition is not obviously dead

Multiple neighboring mechanisms were close enough to baseline that the high-level idea does not look absurd.

## 2. The exact LAO formulation was a bad fit

The original "bias attention toward earlier chunks" formulation was:

- expensive
- indirect
- hard to kernelize well
- and not expressive enough to justify that cost

## 3. "Completed-chunk memory" is more promising than LAO bias, but still not enough as tried

The memory-family variants generally looked healthier than exact-v1 LAO, but none became clear winners.

## 4. CMOD is the strongest descendant tried so far, but still failed where it mattered

It passed:

- Spark screens
- `1xH100` preflight
- `8xH100` preflight

It failed:

- official `8xH100` 10-minute lane

That is a meaningful negative result, not just a systems miss.

---

## Current Status by Branch

| Branch | Core idea | Best evidence | Main failure mode | Status |
|---|---|---|---|---|
| `LAO v1` | Add chunk-level attention prior | Correct, causal, compile-capable, stable enough to judge | Too slow / too indirect / still behind baseline | Parked |
| `CCM` | One completed-chunk memory token per chunk | Near-baseline on 3 seeds | Never a clear replicated winner | Parked |
| `CAM` | Attention-integrated chunk memory | Runs cleanly | Worse and slower on probe | Parked |
| `CRM` | Recurrent chunk-state memory | Runs cleanly | Worse and slower on probe | Parked |
| `CRS` | Recurrent chunk-state residual injection | Runs cleanly | Worse and slower on probe | Parked |
| `CMOD` | Chunk-state modulates MLPs | Best screened Spark win | Diverges / degrades on official `8xH100` lane | Parked |

---

## Questions for External Review

These are the real open questions I would want Claude Opus / GPT Pro to reason about:

1. Was `LAO` fundamentally too weak because it only biases attention routing, not content retrieval?
2. Is there a better embodiment of the original intuition that keeps:
   - completed-chunk causality
   - zero-init equivalence
   - low parameter cost
   - and better systems fit?
3. Was `CMOD` failing because:
   - modulation is intrinsically unstable at the official shape,
   - the recurrence/state formulation is wrong,
   - or the branch simply needs a different stabilization design?
4. Among the remaining plausible pivots, what should come next:
   - richer completed-chunk content memory,
   - cheaper latent memory/state injection,
   - multi-timescale recurrence,
   - or a return to the older stronger non-LAO lane altogether?
5. Is there a way to preserve the original LAO intuition while avoiding the exact score-bias formulation that caused the kernel/throughput problems?

---

## If I Had to Summarize the Failure in Plain English

`LAO` failed because it mostly gave the model a fuzzy pointer toward earlier chunks, but:

- baseline attention already knows how to look backward
- the extra steering signal was too coarse
- it was expensive to implement well
- and when we found cheaper descendants, those also failed to produce a robust official-lane win

So the intuition may still have life, but the concrete mechanisms we tried did not convert that intuition into a competitive result.

---

## Key Repo Files

- original theory / formalized spec:
  - `/Users/zach/Documents/Git/parameter-golf/lao_prototype_spec.md`
- running status / ledger:
  - `/Users/zach/Documents/Git/parameter-golf/LAO_EXECUTION_STATUS.md`
- completed-chunk memory / pivot ledger:
  - `/Users/zach/Documents/Git/parameter-golf/CCM_PIVOT_RESULTS_20260417.md`
- H100 CMOD confirmation:
  - `/Users/zach/Documents/Git/parameter-golf/CMOD_H100_CONFIRMATION.md`

