# AMCAS Project — context

Summary of the project and of the work done so far, so anyone (a teammate
or a new Claude session) can pick it up without the original chat.
Detailed per-experiment entries are in `notes/log.md`.

**Terms.** *BPT (best-per-trace baseline)*: for each trace, the best of
{RoBaRaCoCh, MOP4CLXOR} x 5 fixed policies (plus their 256 B-interleave
versions at 16 channels), picked after the fact on the seed-averaged bandwidth.
It is a baseline, not an upper bound. Older notes, slides, the paper draft and
the analysis scripts call it the "oracle". The word *oracle* now means only a
true upper bound: the *policy oracle* in `KVX128_AdaptiveCAP_Run_Plan.docx`.

## The project

**Address-Mapping and Row-Buffer Policy Optimization for Transformer Attention
Access Patterns.**

Attention and MoE workloads access memory very differently from classic HPC:
irregular gathers over the paged KV cache, and expert-routing indirection in
MoE. Using Ramulator2, we characterise row-buffer hit rates on representative
traces, then propose an address-interleaving or row-buffer policy tuned for
this access class.

**Deliverable:** a trace-driven simulation study, a proposed mapping/policy,
and hit-rate / latency improvement numbers.

**Course phases:** literature review and tool setup → baseline reproduction
and trace characterisation → proposed design and first evaluation →
sensitivity / ablation / baseline comparison → write-up and presentation.

## Status (2026-11-07)

- Read two papers: RoMe and RH+. Good working understanding of transformers.
- Ramulator2 is cloned and built at `~/ramulator2` (commit `c6c7a5d`), with
  the venv at `~/ramulator2/ramulator2-venv`. There are uncommitted codegen
  diffs in 13 DRAM spec files there; they are untouched and should be
  committed or stashed for reproducibility. The AdaptiveCAP files are
  **untracked** there too (no git history, no backup), and the project folder
  is not a git repo: committing / backing up both is overdue.
- Project code is in `~/Documents/AMCAS_Project` (see `README.md`).
- **Part A (A0–A5), B1–B3, B4a, B4b and B7a are done**: 14,670 Ramulator
  runs, no failures, plus the GB10 microbenchmark. Headline (B2, 25 traces x 3 seeds, strict lock step): the
  proposal KVX128 + AdaptiveCAP is **1.43x the best-per-trace baseline (BPT),
  1.51x the best single baseline, 1.99x on the full decode step**.
- **B4a changed the story.** With only 2% drift between concurrent streams,
  lock-step aliasing (R1) mostly disappears and the row hash stops helping
  (prior art 0.88–0.99x BPT). What survives is the 128 B layout +
  adaptive cap on fine-granule KV traffic (1.06–1.6x BPT, 1.4–1.6x prior
  art, at every jitter level). The proposal loses 1–8% on coarse traffic with
  heavy jitter. Rule from now on: **report every comparison in two worlds,
  strict lock step and 2% drift.**
- **B4b (fresh seeds 3–5, both worlds):** B2 reproduces (proposal 1.43x
  BPT). The pre-registered row-hash fix (v2, `KVX128F` / `MOP4CLXORXF`) is
  neutral to slightly worse (1.42x; −12% on a5_serial_B16_ctx1K_i256 in lock
  step) and the v1 flaw did not recur. The no-hash layout `KVC128` is clearly
  worse (0.91x BPT at 2% drift vs 1.08x): our layout needs the hash in
  both worlds. **Open decision:** keep v1, or design v3 and judge on seeds 6–8.
- **B7a (GB10):** no lock-step aliasing penalty (aligned / rotated
  0.986–1.008 over 22 configs); real CTAs start together and drift ~1–4%
  (median d = 0.016), 17–180 KB progress spread. The 2%-drift world is the
  realistic one; lead with it.
- **B4b2 (seeds 6–8):** new row hashes with a distinct odd-weight pattern per
  row bit. v3 (rule fixed a priori) = v1 on average (1.422 vs 1.419 lock step,
  1.074 vs 1.073 drift) and removes v1's recurring MoE failure (worst seed
  1.002 vs 0.877); v4 (tuned on dev seeds) overfitted. Keep v1 as the
  proposal (user's choice), carry v3 as the robust alternative.
- **B4c (seeds 9–11):** region-aware mapping RA128 (weights -> MOP4CLXORX,
  KV -> KVX128) fixes MoE but loses overall with AdaptiveCAP (KV traffic trains
  shared banks to long caps); with CAP4 it is best on multi-stream traffic in
  both worlds. -> B4e: region-aware AdaptiveCAP ("RAdaptive", built in
  `~/ramulator2-rp`, bit-identical to Adaptive without weight regions).
- **B4d (16 channels, seeds 12–14), done:** proposal holds; best as per-channel
  KVX128 behind the default 32 B channel interleave (vs BPT 1.462 lock step /
  1.226 drift; prior art 1.112 / 0.953). Channel-aware `*M` variants are worse
  (1.146 / 1.120). Per-channel was chosen after seeing B4d -> confirmed on fresh
  seeds 18–20 in B4f.
- **B4d addendum (seeds 12–14):** per-channel region-aware RA128 + RAdaptive
  is worse at 16 channels (1.251 / 1.063); RAdaptive on KVX128 +0.5–1%;
  per-channel v3 1.510 / 1.275.
- **B5 (seeds 12–14, 1 channel):** LPDDR5 proposal 1.108 / 1.031 vs BPT
  (1.13x / 1.09x prior art); DDR5 1.122 / 1.035, equal to prior art.
- **B4e (seeds 15–17, 1 channel):** RA128 + RAdaptive 1.434 / 1.080 vs
  proposal 1.435 / 1.071; fixes MoE under drift (0.950 -> 1.012) and the B4c
  collapse. v3 hit the E8 T1 failure this time -> hash version is a lottery.
- **B4f (16 channels, fresh seeds 18–20) = final numbers:** proposal v1
  (per-channel KVX128 + Adaptive) 1.460 lock / 1.921 MS / 1.220 drift vs BPT;
  prior art v1 1.109 / 1.303 / 0.952 (+31.6% / +28.1%); + RAdaptive 1.468 /
  1.938 / 1.230; region-aware 1.245 / 1.055 (not for multi-channel). Open
  limitation: per-head KV at 16 ch (RoBaRaCoCh ~2x every XOR mapper), uniform
  random 0.74.
- **B7b / B7c (2026-11-07 evening): real vLLM MoE model (OLMoE-1B-7B, downloaded to
  ~/models; vLLM eager, Triton MoE backend).**
  - B7c: real block tables and routing logged (data/real/*.npz) match the
    synthetic assumptions (random placement, near-uniform routing). Real vs
    synthetic-twin traces agree within 1–7%. Proposal at 16 ch: 2.03 lock /
    1.30 drift vs BPT, +46% vs prior art at drift.
  - B7b: NVBit 1.8.0 (1.8.1 broken on GB10) with our tool bench/nvbit_amcas.
    Real FlashAttention reads 128 B runs per CTA; MoE tiles ~300 B. Concurrent
    CTAs drift d ~ 0.5 (GPU shared with another user). Real kernels in
    Ramulator: proposal 1.60x BPT / 1.66x prior art at 1 ch; 0.88x BPT /
    1.18x prior art at 16 ch. The 32 B channel interleave cuts the real runs,
    and RoBaRaCoCh wins on MoE tiles.
  - 7,176 more runs. Real vLLM KV layout = K|V per token, head-major 128 KB
    blocks.
- **All simulation steps done (2026-11-07 02:15): 37,998 runs, 0 failed. No
  units running. Only Step 7 (write-up / presentation) remains.** (After B7b/B7c: 45,174 runs.) Final design:
  KVX128 v1 + AdaptiveCAP per channel behind the 32 B interleave, optional
  RAdaptive; region-aware mapping only at 1 channel.
- **B4g (2026-11-21, seeds 24–26, 1 + 16 ch, + v5 on B7 traces; 6,606 runs, 0
- **B4h (2026-11-21, 16 ch, dev seeds 18–20 + fresh 27–29 + B7; 4,788 runs, 0 failed; cumulative 56,568)**: per-channel run size. KVX512 (512 B run) vs KVX128 at 16 ch: +0.9% lock step, +8.2% lock step MS, +3.6% drift; per-head KV and MoE GEMM kernels gain a lot (b7b MoE +34%), but single-stream/sequential traffic loses (classic 0.86→0.69; real KV traces −7.5%). Coarser channel interleave (I128/I256) is worse. KVX128 stays the design; KVX512 is the multi-stream variant. Next fresh seed: 30.
- **B4i (2026-11-21, 16 ch, dev seeds 24–26, confirmed on 27–29 + B7; 1,098 runs, 0 failed; cumulative 57,666)**: layout-aware mapping. KVP128 (KVX128 with PC/SID below the column run) for KV regions with the split per-head layout, KVX128 elsewhere: +12.3% lock step (1.455→1.634; v3 1.658), +10.1% drift (1.219→1.342; v3 1.398), worst trace 0.55→0.74; B7 real KV +4–5%, real split-head trace 0.69→1.10× BPT. Adopted as the 16-channel recommendation. Next fresh seed: 30.
  failed, cumulative 51,780):** non-linear row hash v5 (`KVX128N` /
  `MOP4CLXORXN`, two balanced 7->6-bit S-boxes). It removes the persistent
  lock-step collisions (MoE E8 T1 seed spread 0.99 vs v1 0.57) but also the lucky
  cases, so on average it is not better: proposal v5 1.391 / 1.073 (1 ch lock /
  drift) vs v1 1.417 / 1.079 and v3 1.427 / 1.076; 16 ch 1.495 / 1.257 vs v1 1.450
  / 1.235 and v3 1.524 / 1.288. Real traces: v5 = v1 within 0–5%. Design stays v1;
  v5 = the "robust" option; v3 best average at 16 ch.
- Note: two Claude sessions resumed this conversation at once on 2026-11-06
  and both launched work; the duplicate queue was stopped before producing
  results. Check `systemctl --user list-units 'amcas-*'` before launching.
- A progress report (`reports/AMCAS_progress_report.pdf`, 2026-11-06) and
  team-sync slides (`slides/amcas-team-sync.html`, 2026-11-02) exist.
- `~/ramulator2` now also contains the AdaptiveCAP row policy (new file
  `src/ramulator/controller/rowpolicy/impl/adaptive_cap.cpp`, one line in
  `src/ramulator/controller/CMakeLists.txt`, and its codegen-generated Python
  wrapper). The build runs codegen itself, which is where the 13 spec diffs
  come from.
- The offline mapper / row-buffer model is built (`sim/dram_model.py`), and
  candidate mappings run in Ramulator exactly via trace remapping (no C++).
- The machine is an NVIDIA GB10 (LPDDR5X) with vLLM and a Qwen model
  installed, which can later be used to log real KV block tables and MoE
  routing.

## The core idea, in brief

- DRAM: one open row per bank. A *hit* reads the open row (fast), a *miss*
  needs ACT, a *conflict* needs PRE + ACT (slowest). Higher hit rate gives
  lower latency, higher bandwidth and less energy. But bank parallelism matters
  too, so measure bandwidth alongside hit rate. **Part A showed that
  parallelism, not hit rate, is what limits LLM traffic on the baselines.**
- The two knobs are the **address mapping** (which address bits pick
  channel/bank/row/column) and the **row policy** (open, closed or adaptive).
- LLM traffic is "contiguous chunk, then random jump": KV blocks are
  contiguous inside a block but scattered through the block table, and MoE
  reads whole expert weights at data-dependent locations. Neither classic
  pattern (streaming or random) describes it.
- Proposals, as refined by Part A and B1:
  - **(A) KVX128 mapping:** a 128 B run per bank-row visit, consecutive runs
    rotated over PC → SID → BG, column/bank bits above the run XOR-ed into
    BG/PC/SID (so strided per-head reads rotate too), and a fold of the row
    bits XOR-ed into BG/BA/SID/PC (so *concurrent* streams in different
    blocks / experts / weight panels land in different bank groups).
  - **(B) AdaptiveCAP:** a per-bank cap on the ladder 4 / 8 / 16, trained only
    on counterfactual events: a premature close (the next ACT reopens the same
    row) votes up; a low-cap close followed by another row, or a conflict after
    the row was held past the next-lower cap, votes down. Implemented in C++
    (`adaptive_cap.cpp`). It picks 16 for single streams, 8 for per-head KV,
    and 4 for interleaved streams. Variant `Adaptive2_16` (ladder from 2) also
    covers random lines.
  - The row-hash part of (A) is classic permutation-based interleaving
    (Zhang et al., MICRO 2000), and on its own it recovers most of the
    multi-stream loss. The KV-specific layout adds robustness and per-head /
    fine-interleave gains on top (see B1). Frame the contribution that way.
  - After B4a: the row hash only pays off if streams stay in lock step. The
    timing-independent contribution is the 128 B layout (R2) + AdaptiveCAP
    (R3). Planned next: a region-aware mapping (128 B runs for KV, long runs
    for weights) to stop losing on coarse traffic.

## HBM3 geometry and baseline mappers (decoded from Ramulator source)

Per channel: 2 PC x 2 SID x 4 BG x 4 banks = **64 banks**, 16K rows, 32
columns of 32 B, so **one row = 1 KB**. Bit layouts, LSB → MSB, in 32 B units:
- **RoBaRaCoCh:** Col(5) · PC · SID · BG(2) · BA(2) · Row. 1 KB per bank row.
- **ChRaBaRoCo:** Col(5) · Row(14) · BA · BG · SID · PC. A 256 MiB footprint
  only ever touches 16 of the 64 banks.
- **MOP4CLXOR:** Col[1:0] · PC · SID · BG · BA · Col[4:2] · Row, then column
  bits are XOR-ed into PC/SID/BG/BA. The two halves of a 64 B line go to
  different pseudo-channels. Each bank gets 4 x 32 B of a row per 8 KB, so it
  needs a 64 KB chunk for full row locality.

## Experiment plan

Common setup: HBM3 `HBM3_16Gb_8hi` @ 6400 Mbps, HBM34 controller, FRFCFS,
mappers RoBaRaCoCh / ChRaBaRoCo / MOP4CLXOR, policies Open / Closed /
ClosedCAP4, ≥1M accesses per trace, seeds 0–2. Metrics: hit, miss and
conflict rate, accesses per ACT, bandwidth, average read latency.

**Part A: characterisation**
- **A0** Sanity: seq and rand traces. ✅ done
- **A1** Chunked-random: read C bytes, then jump; C = 64 B … 64 KB. ✅ done
- **A2** Single-sequence paged KV read (Llama-3-8B-like shapes: 8 KV heads,
  head_dim 128, fp16, 2 KB K per token per layer). Block size 8/16/32,
  allocation contiguous/fragmented/scattered, read order whole-block/per-head
  (256 B at a 2 KB stride). ✅ done
- **A3** Batched decode: B = 1/4/16/64 interleaved sequences (1 KB and 256 B
  interleave); per-bank conflict heatmap + short-term bank-group spread. ✅ done
- **A4** MoE expert fetch: 8 experts top-2 and 64 experts top-8, tokens per
  step 1/4/16/64, uniform vs Zipf routing. ✅ done
- **A5** Mixed decode step (attention weights + KV + MoE, serial vs
  overlapped phases). ✅ done
- Outcome: a root-cause list that decides whether to change the mapping,
  the policy, or both. ✅ written (decision: both, mapping first)

**Part B: proposal**
- **B1** Prototype candidates (offline screen + Ramulator check on 9
  representative traces, seed 0). ✅ done
- **B2** Head-to-head on 25 representative A0–A5 traces, seeds 0–2. ✅ done
- **B3** Ablation (mapping only / policy only / both), from the B2 grid. ✅ done
- **B4a** Jitter (start skew, speed drift) and real expert sizes, on the 8
  multi-stream B2 traces. ✅ done (44 traces x 3 seeds, 3,696 runs)
- **B4b** Row-fold fix (every row bit reaches BG) for KVX128 and MOP4CLXORX,
  plus KVC128 (no row hash); both worlds; fresh seeds 3–5. ✅ done (fix not
  better; KVC128 dropped)
- **B4c** Region-aware mapping (per-address-range mapping / starting cap). ← next
- **B4d** Multiple channels (needs a C++ mapper).
- **B5** LPDDR5 / DDR5 generality.
- **B6** No regression on classic seq/rand. ✅ met by `KVX128 + Adaptive2_16`
  (worst trace 0.995x of BPT); the main `Adaptive` loses on rand (0.74x of
  BPT, but 1.32x the best single baseline).
- **B7** Real-hardware check on the GB10 (moved up from optional after B4a):
  CUDA microbenchmark (aligned vs randomly shifted per-CTA buffers), then if
  feasible real vLLM access order (e.g. NVBit), at minimum real KV block
  tables and MoE routing. B7a (microbenchmark) ✅ done; 2b / 2c not started

Tools still to build: a C++ mapper for multi-channel runs (B4). On one channel,
candidates run via remapped traces, which is exact. For B5, `dram_model` needs
the LPDDR5 / DDR5 geometry.

## Results so far (HBM3, 1 channel, peak 51.2 GB/s, mean of 3 seeds)

**A0** (sanity). On seq, all mappers get ~96% hits but bandwidth differs 4×
(MOP4CLXOR 33.7, RoBaRaCoCh 14.9, ChRaBaRoCo 8.1 GB/s). On rand,
RoBaRaCoCh + Closed is best (21.5). Because HBM3 requests are 32 B, "random"
64 B lines still get ~50% hits. "Closed" = `ClosedCAP(cap=1)`, which still lets
a ready queued hit through.

**A1** (chunked-random, C = 64 B … 64 KB).
- The hit rate follows the mapping exactly: RoBaRaCoCh/ChRaBaRoCo give
  1 − 32/C up to C = 1 KB (the row size); MOP4CLXOR gives 0% below 256 B, a 75%
  plateau for 512 B–8 KB, and 96% only at 64 KB.
- RoBaRaCoCh bandwidth is flat at 15–17 GB/s while its hit rate goes from 47%
  to 97%: a ≤ 1 KB chunk sits in one bank group, so it is tCCD_L-bound.
- MOP4CLXOR + CAP4 is best for every C ≥ 512 B (27–34 GB/s), because CAP4's cap
  of 4 equals MOP4CLXOR's 4-access per-bank run.
- No baseline exceeds 34 GB/s (66% of peak) at any C.

**A2** (single-sequence paged KV).
- Allocation (contiguous / fragmented / scattered) has no effect (< 1 GB/s),
  because blocks (≥ 16 KB) are much larger than a row.
- Whole-block reads: best is MOP4CLXOR + CAP4 at 34 GB/s.
- Per-head reads (256 B granules) cut hits to 87% (RoBaRaCoCh) and 49%
  (MOP4CLXOR) and the best bandwidth to 25.2 GB/s (−26%).
- The best policy always matches the per-bank run length: Closed for 2,
  CAP4 for 4, Open for 32.

**A3** (batched decode).
- Batching costs 36% (1 KB interleave) to 72% (256 B interleave) of bandwidth,
  with hit rates nearly unchanged. Most of the loss is there by B = 4.
  Best: 34.1 → 22.0 (1 KB) or 9.4 GB/s (256 B) at B = 64.
- Cause: **lock-step aliasing**. Concurrent CTAs read the same offset of
  their blocks at the same time, and the baseline mappers take bank bits only
  from that offset. Under RoBaRaCoCh every 64-request window touches 1 of 16
  bank-group units and one PC.
- Total per-bank load is balanced (max/mean ≈ 1); the imbalance is in time,
  not space.
- FRFCFS does not recover the locality lost to fine interleaving: Ramulator
  hit rates equal the in-order model's.

**A4** (MoE expert fetch).
- Only the number of concurrently streamed experts N matters: equal N gives
  bit-identical results, and routing skew only matters by changing N.
- Best (MOP4CLXOR + CAP4): 33.7 (N = 1) → 24.5 (N = 2) → 19.2 (N = 8) →
  17.4 GB/s (N ≈ 64), with hit rates unchanged. This is the same aliasing
  as A3.

**A5** (mixed MoE decode step: attention weights by 8 CTA panels + batched
KV + experts; OLMoE-1B-7B-like, scaled 1/32).
- The best baseline (MOP4CLXOR + CAP4) gets 17.3–19.5 GB/s (34–38% of peak);
  with 256 B interleave only 5.4–5.6 GB/s (11%).
- Batch, context and serial vs overlapped phases barely matter. Even B = 1 is
  stuck at 19.5, because every phase is multi-stream, *including the dense
  attention GEMV* (8 size-aligned panels). So R1 hits weight reads too.

**B1** (candidates, Ramulator via remapped traces, 9 traces, seed 0).
- KVX128 with its best cap per trace: **1.42× geomean over the best-per-trace
  baseline (BPT)** (1.55× over MOP4CLXOR + CAP4), never below BPT on any trace.
  Per trace: 1.00–1.02× on seq / rand / kv-whole; 1.28–2.91× on per-head,
  batched, MoE and mixed (mixed step 17.6 → 30.7 GB/s).
- Choosing only between CAP4 and CAP16 per trace keeps 1.31×. A fixed CAP4
  gives 1.22× but loses 23–25% on single streams, hence the two-mode policy.
- Control: MOP4CLXOR + the same row hash ties KVX128 at a fixed CAP4
  (1.22× / 1.33×) and is slightly better on seq / mixed, but drops to 0.64×
  on rand. With the per-trace policy it reaches 1.31× vs KVX128's 1.42×.
- The best fixed policy for every candidate is the matched cap (run / 32 B).

**B2 + B3** (25 traces x 3 seeds, 5 mappers x 7 policies, 2,625 runs).
Geomean speedup vs the best-per-trace baseline (BPT):

| config | classic | chunked | KV single | KV batched | MoE | decode step | all |
|---|---|---|---|---|---|---|---|
| best single baseline (MOP4CLXOR+CAP4) | 0.75 | 0.83 | 0.97 | 0.94 | 1.00 | 1.00 | 0.94 |
| MOP4CLXORX + CAP4 (prior-art hash) | 0.76 | 0.83 | 0.96 | 1.37 | 1.45 | 2.00 | 1.29 |
| **KVX128 + Adaptive (proposal)** | 0.87 | 1.04 | 1.11 | 1.65 | 1.43 | 1.99 | **1.43** |
| KVX128 + Adaptive2_16 | 1.05 | 1.01 | 1.11 | 1.59 | 1.38 | 1.93 | 1.41 |

- Ablation vs the best single baseline: policy only 0.98, hash only (prior
  art) 1.37, mapping only 1.38, **both 1.51**.
- Hit rate 64.8% → 78.5%; read latency (incl. queueing) −29%, −40% on the
  decode step.
- Against prior art: +10.6% overall, coming from KV single / batched,
  chunked, classic and fine-interleave traffic. Tied on the decode step and
  1.4% behind on MoE, so the decode-step gain itself comes from the row hash.
- Weakness: the 6-bit row-hash fold never moves BG for power-of-two-aligned
  regions that differ only in high row bits (MoE E8 T1, seed 2: 21.7 vs 37.6
  GB/s; the prior-art control is affected too). Fix planned for B4.

**B4a** (8 multi-stream B2 traces x 5 jitter levels + real expert sizes,
4 mappers x 7 policies, 3 seeds, 3,696 runs). Geomean over the 8 traces:

| level | BPT GB/s | prior art vs BPT | **proposal vs BPT** | proposal vs prior art |
|---|---|---|---|---|
| none (lock step) | 14.1 | 1.77 | **2.02** | 1.14 |
| skew 4K | 24.7 | 0.98 | **1.13** | 1.15 |
| skew 64K | 27.7 | 0.88 | 0.97 | 1.11 |
| drift 2% | 24.5 | 0.99 | **1.13** | 1.14 |
| drift 10% | 26.4 | 0.92 | 1.03 | 1.13 |

- Lock-step aliasing is fragile: 2% drift lifts BPT 14.1 → 24.5 GB/s.
- Fine-granule traffic (per-head KV, 256 B interleave): the proposal stays at
  26–27 GB/s at every level (74% hits vs 47–52%), 1.06–1.6x BPT and
  1.4–1.6x prior art under jitter.
- Coarse traffic (1 KB interleave) with heavy jitter: proposal 0.92–0.99x
  BPT (MOP4CLXOR + CAP4); prior art 3–9% above the proposal. Mapping
  (KVX128 + CAP4 0.94–1.01x) plus up to 5% from AdaptiveCAP vs fixed CAP4.
- MoE E8 T1 at 64K skew: 26.3 vs 32.5 GB/s (−19%), partly the row-fold flaw.
- Real expert sizes (21 MiB, 3 MiB): baselines identical to power-of-two; the
  lock-step row-hash gain shrinks (E8: prior art 31.0 → 28.0 GB/s).

**B4b** (25 B2 traces lock step + 16 multi-stream at 2% drift, seeds 3–5,
7 mappers x 7 policies, 6,027 runs). Geomean vs BPT (lock step all /
lock step MS / drift MS): best single 0.94 / 0.98 / 0.94; prior art v1 1.30 /
1.61 / 1.01; prior art v2 1.28 / 1.58 / 1.01; **proposal v1 1.43 / 1.72 /
1.08**; proposal v2 1.42 / 1.70 / 1.08; KVC128 + Adaptive 0.99 / 0.96 / 0.91;
KVX128F + CAP4 1.29 / 1.71 / 1.09. At drift, the proposal is 0.95x on MoE and
0.88x on a3_B4_whole.

**B7a** (GB10 microbenchmark, `bench/aliasing.cu`): aligned vs rotated
0.986–1.008, aligned vs shifted 0.997–1.077; ~240 GB/s at ≥ 192 CTAs. CTA
timing: start skew 40–160 B, speed spread d 0.003–0.044, progress spread
17–182 KB (576-CTA unroll-1 timing excluded: CTAs not all concurrent).

**Best baseline per access class:** seq 66% of peak; KV whole 66%; KV per-head
49%; batched KV 18–43%; MoE (≥ 2 experts) 34–48%; full decode step 34–38%.

## Part A root causes → what Part B changes

- **R1, lock-step aliasing (mapping).** This is the largest effect (−36% to
  −72%), and it also affects dense multi-CTA weight reads (A5). Fix: hash bits
  above the block (block ID / row bits) into BG / BA / SID / PC. **B4a
  caveat:** R1 only appears under near-perfect lock step; 2% drift removes
  most of it. Whether it matters depends on real GPU timing (B7).
- **R2, granule vs row-run mismatch (mapping).** RoBaRaCoCh keeps 1 KB in one
  bank group (locality without parallelism); MOP4CLXOR splits everything
  (parallelism without locality below 256 B). Fix: one granule-sized run
  (256 B) per bank row, with consecutive runs rotated across PC / BG.
- **R3, the per-bank run length varies (policy).** It is 2, 4, 8 or 32 accesses,
  and a mismatched fixed policy costs 10–45%. Fix: count/stream-aware close
  (proposal B), or a mapping that fixes the run length.
- **Not causes:** block-table fragmentation, whole-trace bank imbalance, MoE
  routing skew. ChRaBaRoCo is dominated everywhere; keep it only as a lower
  bound.
- **Decision: change both, mapping first.** Outcome of B1: KVX128 (mapping)
  + a two-mode cap of 4 / 16 (policy).

## Next steps (after B4a; same order as README "Plan from here")

0. *Done since this list was written:* B7a microbenchmark and B4b (see
   Results). Remaining from them: decide row hash v1 vs a v3 (judged on
   seeds 6–8), and look into the v2 regression on the 256 B-interleave
   decode step.
1. **B7, real-GPU check (GB10)**, in parallel with 2. CUDA microbenchmark:
   many CTAs each streaming their own buffer, all at the same
   power-of-two-aligned offset vs each randomly shifted. A gap means aliasing
   happens on real hardware; no gap is also reportable (GB10 is LPDDR5X and
   real controllers already hash addresses). Then, if feasible, record real
   per-CTA access order (NVBit) to calibrate the drift level; at minimum, log
   vLLM block tables and MoE routing and replay them through `gen_trace.py`.
2. **B4b, safe mapping in both worlds.** Fold every row bit into BG (e.g. BG
   ^= 2-bit fold of the whole row, before the 6-bit fold) in
   `sim/dram_model.py`, for KVX128 and MOP4CLXORX alike; check bijectivity.
   Also run KVC128 (layout without row hash; already defined). Evaluate on
   the B2 traces, lock step and 2% drift, on fresh seeds 3–5.
3. **B4c, region-aware mapping.** Range registers pick the mapping per region:
   128 B runs for KV, a long-run layout for weights / experts; optionally a
   per-region starting cap for AdaptiveCAP. Goal: keep the KV gain and close
   the 1–8% coarse-traffic gap, in both worlds; ablate vs one mapping and
   prior art.
4. **B4d, multiple channels.** KVX128 (and the B4c mapping) as a C++ mapper
   next to `mop4clxor.cpp`; re-run the key comparison in both worlds. These
   become the final numbers.
5. **B5, LPDDR5 / DDR5.** Add their geometry to `dram_model`; repeat the main
   comparison. LPDDR5 also ties back to the GB10.
6. **Write-up and presentation.** Diagnosis (incl. how much drift removes
   R1), design (granule-matched run + adaptive cap, region-aware), evidence
   in both worlds, vs baselines and prior art, one and many channels.

## Modelling choices to remember (and revisit in B4)

- KV layout is vLLM-style per layer: K region + V region, blocks of
  `[block_size, 8, 128]` fp16. Four layers share the 256 MiB footprint and one
  block table. `whole` reads each block's K then V; `per_head` reads head by
  head.
- Concurrency (batch > 1, MoE) is modelled as round-robin interleaving at a
  fixed granularity (1 KB default, 256 B variant). Strict lock step by
  default; `--skew-bytes` / `--drift` add jitter (B4a). Jitter has its own RNG
  (`default_rng([seed, 1])`), so jittered traces read the same blocks /
  experts. How much jitter is realistic is unknown until B7.
- MoE experts default to power-of-two sizes; `--expert-bytes` sets real
  sizes (B4a: does not change the baselines, slightly reduces the lock-step
  row-hash gain).
- One channel only. With more channels, `CacheLineInterleave` channel bits will
  interact with R1.
- The offline model (`sim/dram_model.py`) is in-order and open-page. Its hit
  rate is within ~3 points of Ramulator Open on A0/A3, so use it for trends,
  per-bank structure and window spread, and Ramulator for reported numbers.

## Gotchas found along the way

- Ramulator's `LoadStoreTrace` format is `LD <addr>` / `ST <addr>` with no
  comment lines, so trace parameters live in `<trace>.meta.json` (the
  pattern's own arguments are under `args`).
- The Python class is `ClosedCAP`, not `ClosedCap`.
- `CacheLineInterleave` picks the channel from the bit just above the request
  size. 64 B-aligned traces on HBM3 therefore all went to channel 0 until
  traces were split into 32 B requests.
- Read latency includes queueing (the trace frontend sends as fast as the
  controller accepts), so treat hit/conflict rate and bandwidth as the main
  metrics.
- Run time scales with *simulated* cycles: low-bandwidth configs take up to
  ~90 s per run vs ~4 s for fast ones. A2–A4 (~1,300 runs) took ~40 min at 18 jobs.
- Interleaving concurrent streams at exactly the row size (1 KB) hides
  inter-stream conflicts for RoBaRaCoCh. Always also test a sub-row interleave.
- The MOP4CLXOR source comment says "XOR row bits" but the code XORs column bits.
- An XOR hash that feeds PC/SID first does little when a slot already spans
  both PCs; feed the bank-group bits first.
- `cmake --build ~/ramulator2/build` also runs Ramulator's codegen (DRAM spec
  C++ files and Python wrappers). After any rebuild, re-run a few stored
  configs and check they are bit-identical (done after the AdaptiveCAP build).
- Checks done before trusting candidate results: every mapper is a bijection
  over the full channel; the remap trick is bit-identical to native MOP4CLXOR;
  B1 traces are byte-identical to the Part A traces they stand for.

## How to run

```
source ~/ramulator2/ramulator2-venv/bin/activate
cd ~/Documents/AMCAS_Project
python sim/sweep.py configs/a2.yaml --jobs 18     # any of a0..a4; restartable
python analysis/plot_a2.py                       # figures + summary.csv in results/partA_characterisation/a2_kv_single_sequence/
python sim/dram_model.py --mapper MOP4CLXOR --decode 0 32 64 96   # offline decoder
python sim/sweep.py configs/b1.yaml --jobs 18     # candidate mappers are remapped automatically
python analysis/b1_screen.py; python analysis/plot_b1.py
python sim/sweep.py configs/b2.yaml --jobs 18     # ~1 h; needs AdaptiveCAP built into ~/ramulator2
python analysis/plot_b2.py                       # B2 head-to-head + B3 ablation
python sim/sweep.py configs/b4a.yaml --jobs 18    # jitter / real expert sizes
python analysis/plot_b4a.py
```
