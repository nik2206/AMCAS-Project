# AMCAS_Project

**Address-Mapping and Row-Buffer Policy Optimization for Transformer Attention
Access Patterns.**

We simulate how the memory (DRAM) of an AI accelerator handles the memory
traffic of large language model (LLM) inference, find out why it performs
badly, and propose a better design. Everything is simulated with
[Ramulator2](https://github.com/CMU-SAFARI/ramulator2), a cycle-accurate DRAM
simulator. No real hardware is changed.

The first part of this README explains the ideas and the work done so far in
plain words. The second part ([Using the code](#using-the-code)) is the
technical reference. Full numbers and reasoning for every experiment are in
`notes/log.md`, and a condensed project summary is in `PROJECT_CONTEXT.md`.

---

## 1. The basics

### How DRAM works (the parts that matter here)

- Memory is split into **banks**. Our simulated memory (one channel of HBM3,
  the memory used on AI GPUs) has **64 banks**, and they can all work at the
  same time.
- Each bank is a grid of **rows**. One row is 1 KB here. To read anything,
  the bank must first copy the whole row into its **row buffer**, which is
  like opening a page of a book. A bank can have only **one row open at a
  time**.
- Every read is then one of three cases:

  | case | what happens | speed |
  |---|---|---|
  | **hit** | the row we need is already open | fast |
  | **miss** | no row is open; open (ACT) the row first | slower |
  | **conflict** | a different row is open; close it (PRE), then open ours | slowest |

- **Hit rate** (share of reads that are hits) measures *locality*: how well
  we reuse an open row.
- **Parallelism** matters just as much: if all reads go to one bank, the
  other 63 sit idle. There are also timing limits *within a bank group*
  (4 banks): back-to-back reads to the same group must wait longer than reads
  to different groups. So a high hit rate alone does not mean fast memory.
- **Bandwidth** (GB/s) is the end result we care about most. The peak of one
  HBM3 channel is **51.2 GB/s**.

### The two design knobs we study

1. **Address mapping.** A memory address is just a number. The mapping decides
   which bits of that number choose the bank, the row and the column. For
   example, if the lowest bits choose the column, then neighbouring addresses
   land in the same row (good locality). If the lowest bits choose the bank,
   then neighbouring addresses are spread across banks (good parallelism).
   You cannot get both from the same bits, so the mapping is a trade-off.
2. **Row-buffer policy.** How long a bank keeps a row open:
   - **Open**: keep it open until someone needs a different row. Good when
     the next read is likely in the same row.
   - **Closed**: close it right after each read. Good when the next read is
     likely somewhere else (turns slow conflicts into faster misses).
   - **ClosedCAP\<n\>**: close after n reads to that bank. A middle ground.

The best mapping and policy depend on the **access pattern**, which is why
LLMs need their own study.

### Why LLM memory traffic is special

During inference (generating text one token at a time, called *decode*), the
GPU mostly reads two things:

- **The KV cache.** For every earlier token, the model stores its "keys" and
  "values". Systems like vLLM store this cache in fixed-size **blocks**
  (e.g. 16 tokens each) scattered across memory, like pages in an operating
  system. A read is "read one block from start to end, then jump to a random
  other block". Some GPU kernels read only one attention **head** at a time,
  which means small 256 B pieces with gaps between them (*per-head* order).
- **Weights.** In **Mixture-of-Experts (MoE)** models, each token only uses a
  few "expert" sub-networks, chosen at run time. Their weights are big
  contiguous regions, read at locations that depend on the routing.

On top of that, many reads happen **at the same time**: many sequences in a
batch, many experts, many GPU thread blocks (CTAs). Classic memory research
assumes either a *sequential* stream or *random* reads. LLM traffic is
neither: it is "contiguous chunks + random jumps + many streams at once".

### How we run experiments

1. **Make a trace.** `traces/gen_trace.py` writes a file listing memory
   addresses in the order a GPU would read them (`LD <address>` per line),
   about 2 million reads each. We generate the patterns synthetically from
   realistic model shapes (Llama-3-8B, Mixtral, OLMoE).
2. **Simulate.** Ramulator2 replays the trace on HBM3 with a chosen mapping
   and policy, and reports hits, misses, conflicts, bandwidth and latency.
3. **Sweep.** Each experiment (a YAML file in `configs/`) runs every
   combination of trace x mapping x policy x random seed (0, 1, 2). Results
   go to `results/<part>/<exp>_<description>/` (see `results/README.md`).
4. **Plot and summarise.** `analysis/plot_<exp>.py` makes the tables and
   figures.

### The baselines we compare against

Ramulator's three built-in mappings:

| mapping | in plain words | strength | weakness |
|---|---|---|---|
| **RoBaRaCoCh** | fills a whole 1 KB row in one bank, then moves to the next bank | high hit rate | little parallelism |
| **ChRaBaRoCo** | fills a bank completely before moving on | none here | only uses 16 of 64 banks; a lower bound |
| **MOP4CLXOR** | puts 128 B in a bank, then moves on, with some XOR scrambling | high parallelism | low hit rate for small chunks |

Policies: Open, Closed, ClosedCAP4 (Ramulator's default), and later CAP8/CAP16.

Two reference points used in the results:
- **Best single baseline**: the one fixed baseline configuration that is best
  on average: **MOP4CLXOR + ClosedCAP4**.
- **Best-per-trace baseline (BPT)**: for each trace separately, the best
  baseline configuration picked after the fact (hardware cannot do this).
  The choice is made on bandwidth averaged over seeds, and that same
  configuration is then used for every seed of the trace. Candidates:
  {RoBaRaCoCh, MOP4CLXOR} x {Open, Closed, CAP4, CAP8, CAP16}, i.e. 10
  configurations at 1 channel; at 16 channels the 256 B-interleave versions of
  both mappings are added (20 configurations). ChRaBaRoCo, prior art
  (MOP4CLXORX) and adaptive policies are not candidates. BPT is a strong
  baseline, not an upper bound: our designs beat it.
  *Naming:* earlier notes, the slides, the paper draft, the analysis scripts
  and the result CSVs call this the "oracle". From 2026-12-20 the word
  "oracle" is kept only for a true upper bound (see the run plan, which defines
  the *policy oracle*).

---

## 2. Work done so far

The project has two parts. **Part A** measures how the existing designs
handle LLM traffic and finds *why* they lose bandwidth. **Part B** proposes a
fix and tests it. So far: **14,670 simulations, none failed**, plus one
real-GPU microbenchmark. All numbers
below are means over 3 seeds (the spread between seeds was under 1%).

### Part A: what goes wrong with today's designs

**A0. Sanity check (purely sequential vs purely random reads).**
Config `configs/a0.yaml`, results `results/partA_characterisation/a0_sanity_controls/`.
- We first checked that the setup gives the textbook answers, and it does.
- First lesson: on sequential reads all three mappings get ~96% hits, yet
  bandwidth differs 4x (MOP4CLXOR 33.7, RoBaRaCoCh 14.9, ChRaBaRoCo 8.1 GB/s).
  **Hit rate is not the whole story; using many banks at once matters as
  much.** From here on we always report both.

**A1. Chunked-random (read C bytes in a row, then jump; C = 64 B to 64 KB).**
Config `configs/a1.yaml`, results `results/partA_characterisation/a1_chunked_random/`.
- This is the simplest model of "read a block, then jump".
- The hit rate follows the mapping exactly: RoBaRaCoCh reuses rows from small
  chunks; MOP4CLXOR needs 64 KB chunks to get full row reuse.
- Even at a 97% hit rate, RoBaRaCoCh stays at ~16 GB/s, because the whole chunk
  sits in one bank group.
- Best baseline everywhere above 512 B: MOP4CLXOR + CAP4. It wins because
  MOP4CLXOR gives each bank exactly 4 reads in a row and CAP4 closes after
  exactly 4. **A policy works best when its cap matches how many reads in a
  row each bank gets** (we call this the *run length*).
- No baseline gets above 34 GB/s (66% of peak) for any chunk size.

**A2. One sequence reading its KV cache.**
Config `configs/a2.yaml`, results `results/partA_characterisation/a2_kv_single_sequence/`.
- Llama-3-8B-like shapes, 4096-token context. We varied the block size (8 /
  16 / 32 tokens), how blocks are placed (contiguous / fragmented / scattered),
  and the read order (whole block vs per-head).
- How blocks are scattered does **not** matter: blocks are much bigger than a
  row.
- Per-head reading **does** matter: best bandwidth drops from 34.0 to
  25.2 GB/s (−26%).
- The best policy again matched the run length (Closed for 2, CAP4 for 4,
  Open for 32). Different read orders give different run lengths, so **no
  single fixed policy is right for all of them**.

**A3. Batched decode (B = 1, 4, 16, 64 sequences read at the same time).**
Config `configs/a3.yaml`, results `results/partA_characterisation/a3_kv_batched_decode/`.
- Concurrent reads are modelled by taking turns between sequences, 1 KB (or
  256 B) at a time.
- Batching costs **36% to 72%** of bandwidth (34.1 → 22.0 GB/s, or 9.4 GB/s
  with 256 B turns), while the hit rate barely changes. Most of the loss is
  already there at B = 4.
- **Why (the main finding of the project): "lock-step aliasing".** All
  sequences read the *same position inside their own block* at the same time.
  The baseline mappings choose the bank from that position only, so all
  sequences pile onto the same bank group at once while the others are idle.
  Over the whole run every bank gets equal work; the problem is that they get
  it at different *times*.

**A4. MoE expert weights.**
Config `configs/a4.yaml`, results `results/partA_characterisation/a4_moe_expert_fetch/`.
- 8 experts / pick 2 (Mixtral-like) and 64 experts / pick 8 (OLMoE-like),
  1 to 64 tokens per step, uniform or skewed routing.
- Only the number of experts read at once matters: bandwidth drops 33.7 →
  24.5 → 19.2 → 17.4 GB/s for 1 → 2 → 8 → ~64 experts. Same aliasing as A3:
  every expert is read from its start at the same time.

**A5. A full MoE decode step (attention weights + KV cache + experts).**
Config `configs/a5.yaml`, results `results/partA_characterisation/a5_mixed_moe_decode_step/`.
- OLMoE-1B-7B-like layer, scaled down to fit in a trace; the three phases run
  one after another or overlapped.
- The best baseline reaches only **34–38% of peak** (17–19.5 GB/s), and 11%
  with fine-grained turns. Even the dense attention-weight read suffers,
  because 8 thread blocks read 8 equal slices at once: aliasing again.

**Part A conclusion: three root causes.**
- **R1, lock-step aliasing** (a mapping problem, the biggest effect): streams
  read at the same time collide on the same banks.
- **R2, wrong chunk size per bank** (mapping): RoBaRaCoCh keeps too much in one
  bank (no parallelism), MOP4CLXOR keeps too little (no row reuse) for the
  128 B–2 KB pieces LLMs read.
- **R3, run length varies** (policy): the right close-after-n changes with the
  read pattern, so any fixed policy is wrong somewhere (costs 10–45%).
- Not problems: block scattering, total per-bank imbalance, routing skew.

Decision: change **both** the mapping and the policy.

### Part B: our proposal and how it compares

**The proposal has two halves.**

1. **KVX128, a new address mapping.**
   - Keeps 128 B (4 reads) together in one bank row, so small chunks still get
     row hits (fixes R2).
   - Sends the next 128 B to a different bank group, so a stream uses many
     banks (fixes R2).
   - Mixes the *higher* address bits (which say which block / expert / slice
     we are in) into the bank choice with XOR. Two streams at the same
     position in different blocks then go to different banks (fixes R1).
2. **AdaptiveCAP, a new row policy** (C++, added to Ramulator in
   `~/ramulator2/src/ramulator/controller/rowpolicy/impl/adaptive_cap.cpp`).
   - Each bank picks its own cap (close after 4, 8 or 16 reads) and learns it
     while running: if it closed a row and then had to reopen the same row,
     it closed too early, so its cap goes up; if keeping the row open longer
     would not have helped, it goes down (fixes R3).
   - Variant `Adaptive2_16` also allows a cap of 2, which helps random reads.

How candidate mappings are simulated without writing C++: `sim/dram_model.py`
rewrites every address in a trace so that Ramulator's simple RoBaRaCoCh mapping
places it exactly where the new mapping would. This was checked to give
bit-identical results. It only works for one channel.

**B1. Screening candidate mappings.** Config `configs/b1.yaml`, results
`results/partB_proposal/b1_candidate_mappings/`.
- First an offline check (`analysis/b1_screen.py`, no simulator) of several
  variants: KV / KVC / KVX with 128, 256 or 512 B per bank.
- Then Ramulator on 9 representative traces: KVX128 was best overall (1.42x the
  BPT, never worse than it on any trace).
- We also tested a **prior-art control**, MOP4CLXORX: an existing baseline plus
  the same XOR of high bits, a known technique (Zhang et al., MICRO 2000). It
  recovers much of the gain on its own, so we report our gain *on top of* it.
- With a fixed policy, KVX128 lost up to 25% on single streams. That is why the
  adaptive policy was built.

**B2. Head-to-head comparison** and **B3. ablation** (which half helps how
much). Config `configs/b2.yaml` (25 traces from A0–A5, 3 seeds, 2,625 runs),
results `results/partB_proposal/b2_head_to_head_and_ablation/`.

Speedup in bandwidth (geometric mean over traces):

| configuration | vs best single baseline | vs BPT | full decode step vs BPT |
|---|---|---|---|
| best single baseline (MOP4CLXOR + CAP4) | 1.00 | 0.94 | 1.00 |
| prior art (MOP4CLXORX + CAP4) | 1.37 | 1.29 | 2.00 |
| **proposal (KVX128 + Adaptive)** | **1.51** | **1.43** | **1.99** |

- Hit rate rises from 64.8% to 78.5%; average read latency drops 29%.
- Ablation: the policy alone 0.98x, the mapping alone 1.38x, **both
  together 1.51x**. Each half needs the other.
- Versus prior art: +10.6% overall, mainly on KV-cache reads, small chunks and
  fine-grained interleaving. On the full decode step the two are tied, so that
  gain comes from the known XOR technique.
- `KVX128 + Adaptive2_16` is never worse than BPT on any trace
  (worst 0.995x), including plain sequential and random reads. The main
  `Adaptive` version loses on random reads (0.74x BPT).
- **Known weakness:** for some placements of memory regions the XOR never
  changes the bank group (e.g. one MoE trace: 21.7 vs 37.6 GB/s depending on
  the seed). The prior-art control has the same flaw. A fix is planned; it was
  deliberately not tuned on these results.

**B4a. Reality check: what if the streams are not perfectly in step?**
Config `configs/b4a.yaml` (44 traces, 3 seeds, 3,696 runs), results
`results/partB_proposal/b4a_lockstep_drift_check/`.

*Why we ran it.* Every multi-stream trace so far (batched KV, MoE, the decode
step) let the streams take turns in perfect lock step: stream 1 reads its
first 1 KB, then stream 2 reads its first 1 KB, and so on, forever. That is
exactly the situation that creates lock-step aliasing (R1). On a real GPU the
thread blocks start at slightly different times and run at slightly different
speeds, so they drift apart. We also had only used power-of-two expert sizes.

*What we changed.* `traces/gen_trace.py` can now add two kinds of drift
(`--skew-bytes`, `--drift`), using a separate random generator so the traces
read exactly the same blocks and experts, just in a different order:
- **skew**: each stream starts late by a random amount (up to 4 KB or 64 KB
  of its own reads);
- **drift**: each stream runs at a slightly different speed (±2% or ±10%).

MoE experts can also have real, non-power-of-two sizes (`--expert-bytes`;
we tried 21 MB and 3 MB). We re-ran the 8 multi-stream traces of B2 at five
levels (none, skew 4K, skew 64K, drift 2%, drift 10%).

*Results* (geometric mean over the 8 traces; "vs BPT" = compared with the
best baseline for each trace):

| how much drift | best baseline (GB/s) | prior art vs BPT | **proposal vs BPT** | proposal vs prior art |
|---|---|---|---|---|
| none (perfect lock step, as before) | 14.1 | 1.77x | **2.02x** | 1.14x |
| streams start up to 4 KB apart | 24.7 | 0.98x | **1.13x** | 1.15x |
| streams start up to 64 KB apart | 27.7 | 0.88x | 0.97x | 1.11x |
| speeds differ by ±2% | 24.5 | 0.99x | **1.13x** | 1.14x |
| speeds differ by ±10% | 26.4 | 0.92x | 1.03x | 1.13x |

*What it means, in plain words.*
1. **Lock-step aliasing is fragile.** With even 2% speed difference, the
   streams stop colliding on the same banks by themselves, and the old
   baselines jump from 14.1 to 24.5 GB/s. The big losses of Part A
   (−36% to −72%) only happen if the streams really stay in step.
2. **So the XOR "row hash" (the prior-art trick, also inside KVX128) stops
   helping** once there is drift. It even costs a little (0.88–0.99x). The
   "1.99x on the decode step" from B2 only holds in the perfect-lock-step
   world.
3. **What survives is our 128 B layout (R2).** On traffic that comes in small
   pieces (per-head KV reads, streams that switch every 256 B), the proposal
   stays at ~26.5 GB/s at every drift level: **1.06–1.6x BPT
   and 1.4–1.6x prior art**, because it keeps 74% row hits where the baselines
   get 47–52%. This gain does not depend on lock step.
4. **Where we now lose.** On coarse traffic (streams that switch every 1 KB)
   with heavy drift (64 KB skew or ±10% speed), the proposal is 1–8% *below*
   the best baseline (MOP4CLXOR + CAP4); with mild drift it is 0.98–1.12x.
   Most of the loss comes from the mapping, but the adaptive policy adds up
   to 5% (it does not quite match a fixed close-after-4). Prior art beats the
   proposal by 3–9% on this traffic. MoE with only 2 experts loses up to 19%
   at 64 KB skew, partly because of the known XOR weakness.
5. **Real expert sizes do not change the baselines**: 21 MB and 3 MB experts
   alias exactly like power-of-two ones when in lock step, and stop aliasing
   with drift, like everything else. In lock step they do shrink what the XOR
   recovers (e.g. 2 experts: prior art 31.0 → 28.0 GB/s).

*Bottom line.* Whether lock-step aliasing matters depends on how real GPUs
behave, which our synthetic traces cannot tell us. Our proposal's advantage
on small-granule KV reads is real either way.

**B4b. Fixing the XOR weakness, and is the XOR needed at all?**
Config `configs/b4b.yaml` (the 25 B2 traces in lock step + the 16
multi-stream ones at 2% drift, **new seeds 3–5**, 6,027 runs), results
`results/partB_proposal/b4b_row_hash_v2/`.

*What we tried.* (1) A fixed XOR ("v2", mappers `KVX128F` and
`MOP4CLXORXF`): every high address bit can now change the bank group. This
fix was decided before B2's results were looked at, and judged on new seeds.
(2) The same 128 B layout with no XOR at all (`KVC128`).

*Results* (geometric mean vs BPT; "MS" = the 16 multi-stream
traces):

| configuration | lock step, all 25 | lock step, MS | 2% drift, MS |
|---|---|---|---|
| best single baseline | 0.94 | 0.98 | 0.94 |
| prior art (old XOR) | 1.30 | 1.61 | 1.01 |
| prior art (fixed XOR) | 1.28 | 1.58 | 1.01 |
| **proposal (old XOR)** | **1.43** | **1.72** | 1.08 |
| proposal (fixed XOR) | 1.42 | 1.70 | 1.08 |
| proposal layout, no XOR | 0.99 | 0.96 | 0.91 |

*What it means.*
1. **B2's numbers hold on new seeds** (1.43x BPT, 1.52x the best
   single baseline).
2. **The fix did not help.** The failure it targets did not happen on seeds
   3–5, and the fix costs 12% on one trace (fine-grained decode step in lock
   step). Overall it is neutral to slightly worse. Still to decide: keep the
   old XOR, or design another fix and test it on new seeds 6–8.
3. **Our layout needs the XOR in both worlds.** Without it, the 128 B layout
   falls below the baselines (0.91x at 2% drift vs 1.08x with it). The XOR
   stops helping the *old* layout under drift, but not ours: our layout
   spreads each stream over many bank groups, and the XOR keeps different
   streams from landing on the same ones. `KVC128` is dropped.
4. With 2% drift the proposal is 1.08x BPT and 1.07x prior art, but
   still loses on MoE (0.95x).

**B4b2. A better XOR, tested on new seeds 6–8.** Config
`configs/b4b2*.yaml`, results `results/partB_proposal/b4b2_row_hash_v3_v4/`.

*Why the old XOR fails.* It gives the same pattern to row bits i and i+6, so
two streams whose addresses differ in exactly such a pair of bits still land
in the same bank (10 of the 91 possible pairs). The B4b fix kept that flaw.

*What we tried.* Two new XORs where every row bit has its own pattern, chosen
so that addresses differing in 1, 2 or 3 row bits can never land in the same
bank: **v3** (rule fixed in advance) and **v4** (a variant tuned on the old
seeds 0–5).

*Results* (proposal, vs BPT, new seeds 6–8):

| XOR | lock step | 2% drift | worst single run, multi-stream |
|---|---|---|---|
| old (v1) | 1.42 | 1.07 | 0.88 |
| B4b fix (v2) | 1.41 | 1.07 | 0.84 |
| **v3** | **1.42** | **1.07** | **1.00** |
| v4 | 1.42 | 1.07 | 0.87 |

1. The old XOR's failure came back (one MoE trace, one of three seeds, at
   57% of its other seeds). **Only v3 avoids it**, at the same average.
2. v3 moves gain between traffic types: MoE +13%, full decode step −6%.
3. v4, the variant tuned on old seeds, did not hold up on new ones: a
   reminder of why every decision is judged on unused seeds.
4. We keep the old XOR as the main version and report v3 as the robust
   alternative from here on.

**B4c. Region-aware mapping, tested on new seeds 9–11.** Config
`configs/b4c*.yaml`, results `results/partB_proposal/b4c_region_aware_mapping/`.

*Idea.* The serving software knows which memory holds weights and which holds
the KV cache. Weights get the prior-art layout (best for MoE), the KV cache
gets ours.

*Results* (vs BPT; "MS" = the multi-stream traces):

| configuration | lock step, all | lock step, MS | 2% drift |
|---|---|---|---|
| prior art | 1.28 | 1.58 | 1.01 |
| **proposal (one mapping)** | **1.40** | 1.66 | 1.07 |
| region-aware + adaptive policy | 1.39 | 1.64 | 1.05 |
| region-aware + fixed close-after-4 | 1.29 | **1.70** | **1.09** |

1. Region-aware mapping **fixes MoE** (0.95x → 1.01x at drift).
2. But with the adaptive policy it **loses overall**: on some decode steps it
   is slower than both of its parts (20 GB/s vs 27 and 31). The KV cache and
   the weights share banks; the KV traffic teaches the banks to keep rows
   open long, which hurts the weight reads.
3. With a fixed close-after-4 it is the best design on multi-stream traffic
   in both worlds, but loses on single-stream KV reads.
4. So the policy has to be region-aware too: weight rows close after 4
   reads, KV rows stay adaptive. That is **B4e** (below).

**B4e. Region-aware policy, tested on new seeds 15–17.** Configs
`configs/b4e*.yaml`, results `results/partB_proposal/b4e_region_aware_policy/`.

*What changed.* Our adaptive row policy (C++) now accepts the weight regions:
rows there close after 4 reads and do not count toward what the bank learns.

| configuration | lock step | 2% drift | MoE at drift | traces below BPT at drift |
|---|---|---|---|---|
| prior art | 1.30 | 1.01 | 1.01 | 3 |
| proposal (one mapping) | **1.44** | 1.07 | 0.95 | 6 |
| region-aware mapping only (B4c) | 1.41 | 1.05 | 1.01 | 4 |
| **region-aware mapping + policy** | **1.43** | **1.08** | **1.01** | **3** |

1. **The collapse is gone** (the bad decode step: 20 → 31 GB/s).
2. **Region-aware mapping + policy never loses to the one-mapping proposal**
   and fixes MoE under drift. The average gain is small (+1% at drift),
   because weights are a minority of our traffic mix.
3. **The XOR version is a lottery in lock step.** This time the new XOR (v3)
   hit the MoE failure and the old one (v1) did not. With 2 of 8 aligned
   experts active, any XOR of this kind maps some expert pairs onto the same
   bank groups; which pair a seed draws decides it. Under drift all versions
   are equal. We keep the old XOR (v1).

**B4d. 16 memory channels, tested on new seeds 12–14.** Config
`configs/b4d*.yaml`, results `results/partB_proposal/b4d_16_channels/`.

*What we did.* One full HBM3 stack (16 channels, 819 GB/s peak), same 41
traces. Two ways to add channels to our layout: keep Ramulator's default
(consecutive 32 B pieces go to consecutive channels) and use our layout inside
each channel ("per-channel"), or keep each 128 B run inside one channel and
hash the channel choice ("channel-aware").

*Results* (vs BPT):

| configuration | lock step, all | lock step, MS | 2% drift |
|---|---|---|---|
| best single baseline | 0.87 | 0.89 | 0.84 |
| prior art | 1.11 | 1.31 | 0.95 |
| proposal, channel-aware | 1.15 | 1.36 | 1.12 |
| region-aware, channel-aware | 1.13 | 1.33 | 1.02 |
| **proposal, per-channel** | **1.46** | **1.93** | **1.23** |

1. The proposal **holds at 16 channels** and beats prior art on every seed.
2. The **per-channel** version is clearly best: +32% over prior art in lock
   step, +29% at 2% drift (309 vs 240 GB/s). Keeping 128 B in one channel
   gives more row hits but piles bursts onto a few channels. Part of this gap
   may come from the simulator's single in-order request stream, which stalls
   whenever one channel's queue is full.
3. Without a row hash, MoE collapses at 16 channels (29 GB/s), since experts
   alias in every channel; any hash fixes that.
4. Region-aware mapping does not help at 16 channels, in either form. The
   addendum (same seeds) ran it per channel with the region-aware policy:
   1.25 / 1.06, well below the proposal. The region-aware *policy* on the
   proposal's own layout adds about 1%. Since we picked "per-channel" after
   seeing these results, it was re-tested on fresh seeds (B4f, next).

**B4f. Final 16-channel check, new seeds 18–20.** Configs
`configs/b4f*.yaml`, results `results/partB_proposal/b4f_16ch_final_confirmation/`. **These are the final
multi-channel numbers.**

| configuration (16 channels, per-channel layout) | lock step, all | lock step, MS | 2% drift | 2% drift, GB/s |
|---|---|---|---|---|
| best single baseline | 0.87 | 0.89 | 0.84 | 212 |
| prior art | 1.11 | 1.30 | 0.95 | 242 |
| region-aware mapping + policy | 1.25 | 1.50 | 1.06 | 268 |
| **proposal (128 B layout + adaptive policy)** | **1.46** | **1.92** | **1.22** | **310** |
| proposal + region-aware policy | 1.47 | 1.94 | 1.23 | 312 |

1. **B4d reproduces on fresh seeds** (1.46 / 1.92 / 1.22 vs 1.46 / 1.93 /
   1.23). Against prior art the proposal is **+32% in lock step and +28% at
   2% drift**. Against the best single baseline it is +68% / +46%.
2. **Region-aware mapping is a 1-channel result only.** At 16 channels our
   128 B layout also serves expert weights better than the prior-art layout.
   The region-aware *policy* is a small, repeatable gain (+0.5–1%).
3. **The XOR version is still a lottery**: v3 is about 3% ahead on average at
   16 channels, but individual traces swing up to 2x either way. We keep v1.
4. **What nobody fixes**: per-head KV reads at 16 channels. There plain
   RoBaRaCoCh reaches 160–240 GB/s, while every XOR mapper (ours, prior art
   and the MOP4CLXOR baseline) sits near 100. Uniform random traffic is also
   below BPT (0.74). These are open limitations.

**B5. Is the idea HBM-specific? LPDDR5 and DDR5.** Configs
`configs/b5*.yaml`, results `results/partB_proposal/b5_lpddr5_ddr5/` (seeds 12–14, one channel each).

| memory | proposal vs BPT: lock step / 2% drift | proposal vs prior art | share of peak (proposal / best baseline) |
|---|---|---|---|
| LPDDR5 (the GB10's memory type) | **1.11 / 1.03** | **1.13x / 1.09x** | 82% / 74% |
| DDR5 (one 32-bit sub-channel) | 1.12 / 1.04 | 1.01x / 1.00x | 91% / 81% |

1. **On LPDDR5 the idea carries over**, in both timing worlds, and the
   worst-case run improves a lot (0.85 vs 0.52 of BPT). The adaptive
   policy matters even more there (only 16 banks): with a fixed close-after-4
   the same layout drops to 1.03 / 0.97.
2. **On DDR5 there is little to fix**: the baselines already reach 81–88%
   of peak, every XOR design about 91%, and ours equals prior art.
3. Region-aware mapping with the plain adaptive policy again costs a little,
   as on HBM3 (B4c).

**B7a. Does lock-step aliasing happen on a real GPU?** Code `bench/`,
results `results/partB_proposal/b7a_gb10_lockstep_bench/`.

*What we did.* On the GB10 (LPDDR5X memory), 48 to 576 thread blocks each
read their own buffer. The buffers either all start at the same aligned
offset (the lock-step case), are shifted by random amounts, or start reading
at random points. Each block also records timestamps, which tells us how in
step real thread blocks run.

*Results.*
1. **No aliasing penalty on this GPU.** Aligned buffers are exactly as fast as
   desynchronised ones (within ±1.4% in all 22 configurations), and at most
   0.3% slower than randomly shifted ones (often a few % faster).
2. **Real thread blocks start together but drift apart**: their speeds
   differ by about 1–4% (median 1.6%), and during a run they are spread over
   17–180 KB of progress. That sits between our "2% drift" and "64 KB skew"
   test levels. Strict lock step, as in Part A, does not describe this GPU.
3. Caveats: one GPU with LPDDR5X, not HBM; its memory controller has its own
   address hash, so we cannot tell how much of (1) is drift and how much is
   hardware hashing. Either way, the 2%-drift world is the realistic one.

**B7b / B7c. Real inputs and real kernels (plan steps 2b, 2c).** Model
OLMoE-1B-7B in vLLM on the GB10. Code `real/`, `bench/nvbit_amcas/`. Results
`results/partB_proposal/b7b_real_kernels_nvbit/`, `results/partB_proposal/b7c_real_vllm_inputs/`.

*What we measured.*
1. **Real block placement and expert routing look like our synthetic ones.**
   - Once requests come and go, vLLM's KV blocks land effectively at random
     (4–5% of neighbours are consecutive).
   - Routing is close to uniform: 53 experts active per 16 tokens, vs 56 for
     uniform.
2. **vLLM's real KV layout keeps K and V together per token.** We added this
   layout to the generator.
3. **The real attention kernel reads 128 B pieces at a time**: exactly our
   layout's run per bank. The MoE kernels read weight tiles in ~300 B pieces,
   not long streams.
4. **Real thread blocks drift a lot** (speed spread d ~ 0.5, vs 0.016 in the
   B7a microbenchmark; the GPU was shared at the time). Lock step is not
   realistic; the drift world is.

*Simulations* (geomean vs BPT):

| | 1 channel, lock / drift | 16 channels, lock / drift | vs prior art, 16 ch drift |
|---|---|---|---|
| B7c proposal, real inputs | 1.28 / 1.03 | 2.03 / 1.30 | +46% |
| B7c proposal, synthetic twins | 1.36 / 1.03 | 2.10 / 1.31 | +45% |
| B7b proposal, real kernels (all drift levels) | 1.60 | 0.88 | +18% |

5. **Real inputs change nothing**: real and synthetic agree within 1–7%,
   with the same ranking.
6. **On real kernels at 1 channel the proposal wins everywhere**, 1.6x the
   BPT and 1.66x prior art, even at 20% drift.
7. **New limitation at 16 channels.** The default 32 B channel interleave cuts
   the real 128–300 B pieces across channels. On MoE tiles, plain RoBaRaCoCh
   then beats everything (proposal 0.68–0.94 of it, still 1.18x prior art
   overall). A channel interleave matched to the run size is the open fix.

### Simplifications so far

- ~~Concurrent streams take strict turns~~ and ~~expert sizes are powers of
  two~~: tested in B4a; drift changes the picture a lot, expert sizes do not.
- ~~One memory channel only~~: B4d ran a full 16-channel HBM3 stack. The trace
  frontend is still a single in-order request stream.
- Traces are synthetic, not recorded from real hardware. B7a measured how
  in-step real thread blocks run on the GB10 (1–4% speed spread, tens of KB
  apart), which supports the 2%-drift world; block placement and expert
  choice are still synthetic.

---

## 3. Plan from here

### Where we stand, in one paragraph

We started from three problems (R1 streams colliding, R2 wrong amount of data
per bank, R3 no single right row policy). B4a showed that **R1 only exists if
concurrent streams stay in near-perfect lock step**, and that the classic XOR
fix for it (prior art) does not help once they drift. **R2 and R3 hold up**:
our 128 B layout + adaptive policy beats every baseline on small-granule KV
traffic whatever the timing, by 1.06–1.6x, and beats prior art by 1.4–1.6x
there. B7a answered which world real hardware is in: on the GB10, thread
blocks drift apart and aligned streams cost nothing, so the 2%-drift world is
the one to lead with. B4b showed our layout still needs the XOR there; B4b2
found a better XOR (v3) that removes the worst cases at no average cost. B4c
showed region-aware mapping fixes MoE but needs a region-aware row policy.
B4e added that policy: with it, region-aware mapping never loses at 1 channel.
B4d and B4f (fresh seeds) showed the proposal holds at 16 channels, best with
our layout applied per channel behind the default 32 B channel interleave:
1.46x / 1.22x vs BPT in lock step / drift, +32% / +28% over
prior art. At 16 channels region-aware mapping no longer helps. B5 showed the
idea carries over to LPDDR5 (1.13x / 1.09x prior art) but not to DDR5 (no
gain). B7b / B7c checked everything against a real vLLM MoE model on the GB10:
- real block placement and routing give the same results as our synthetic
  traces;
- the real attention kernel reads exactly 128 B pieces;
- real thread blocks drift strongly;
- at 1 channel the proposal wins on real kernels (1.6x);
- at 16 channels the 32 B channel interleave limits it on real MoE tiles.

**All simulation and measurement steps are done (45,174 runs); only Step 7,
the write-up, remains.**

### Rule for every experiment from now on

Report every comparison in **two worlds**: perfect lock step (as in Part A)
and with 2% drift. A design is only good if it does not lose in either.

### The steps, in order

**Step 1 (B4a). Reality check: drift and real expert sizes. ✅ Done** (see
above).

**Step 2 (B7, moved up from optional). Find out how real GPUs behave.**
*Status (2026-11-07): **done**.
- 2a: B7a.
- 2b: B7b. NVBit captures of real vLLM decode kernels with a small MoE model
  (OLMoE-1B-7B), then simulated.
- 2c: B7c. Real vLLM block tables and routing replayed against synthetic
  twins.

See B7b / B7c above.*
- Why first: it decides how much of the story R1 can carry. If real streams
  run nearly in step, the row hash matters and B2's big numbers stand. If
  they drift, our story is R2 + R3 only.
- 2a. **Microbenchmark on the GB10** (cheap, a day or two): a small CUDA
  kernel where many thread blocks each stream their own buffer. Run it with
  all buffers starting at the same power-of-two-aligned offset (the lock-step
  case) and again with each buffer shifted by a random amount. If the aligned
  version is clearly slower, aliasing happens on real hardware. Caveat: the
  GB10 uses LPDDR5X, and real GPU memory controllers already scramble
  addresses with their own hash, so "no difference" would also be a useful,
  reportable answer.
- 2b. **Real access order** (harder, only if feasible): instrument a vLLM
  decode step (e.g. with a GPU binary-instrumentation tool such as NVBit, if
  it supports the GB10) to record which addresses each thread block reads
  and when. From that, measure how far apart concurrent blocks really are,
  and set the drift level of our traces to match.
- 2c. At minimum, log real KV block tables and MoE routing from vLLM and
  replay them through our generator, so block placement and expert choice
  are real even if timing is modelled.

**Step 3 (B4b). Make the mapping safe in both worlds.**
*Status (2026-11-06): **done** (see B4b above). The fix is neutral to
slightly worse; KVC128 (no XOR) is clearly worse and is dropped. Follow-up
B4b2 (seeds 6–8): new XOR v3 removes the worst cases; v1 kept as the main
version, v3 reported alongside.*
- Fix the XOR weakness: let every high address bit affect the bank-group
  choice (fold the whole row into the bank-group bits), in
  `sim/dram_model.py`. Apply the same fix to the prior-art control so the
  comparison stays fair. Check the mapping is still one-to-one.
- Also test the same 128 B layout **without** the row hash (`KVC128`, already
  defined), since B4a suggests the hash costs a little once streams drift.
- Evaluate on the B2 traces in both worlds, on **new seeds 3–5**, so the
  fix is not tuned on the seeds it is judged on.

**Step 4 (B4c). Region-aware mapping, our own contribution.**
*Status (2026-11-07): **done**. B4c: mapping alone loses with the adaptive
policy. B4e: with the region-aware policy it never loses and fixes MoE under
drift (small average gain). 16-channel check in the B4d addendum and B4f.*
- B1 and B4a both say that different data wants a different amount per
  bank: small-granule KV reads want 128 B (KVX128), while big streaming
  reads (weights, experts, whole blocks) do better with longer runs
  (KVX256 was best on MoE in B1; MOP4CLXOR wins on coarse traffic with drift
  in B4a). One mapping for all memory cannot serve both.
- Idea: the serving software (e.g. vLLM) already knows which address range
  holds the KV cache and which holds weights. A few range registers in the
  memory controller choose the mapping per region: 128 B runs for KV, a
  long-run layout for weights. Optionally each region also gives the
  adaptive policy a starting cap, so it does not relearn at every phase
  change.
- Goal: keep the 1.1–1.25x on KV traffic and close the 3–8% gap on weights,
  in both worlds. Evaluate on the B2 traces with an ablation (one mapping vs
  per-region mappings vs prior art).

**Step 5 (B4d). Multiple channels.**
*Status (2026-11-07): **done**. B4d 5,412 runs + addendum 972; fresh-seed
confirmation B4f (seeds 18–20) 3,192 runs, final numbers above. No C++ was needed:
Ramulator's channel interleave is a pure bit slice, so the remap trick stays
exact (checked bit-identical at 4 and 16 channels). The trace frontend now
ticks once per channel per memory cycle; at 1:1 it capped 16 channels at
~2 channels' worth.*
- Real HBM has 16 or more channels, and the channel-selection bits interact
  with which bank a stream lands on. The remap trick only works for one
  channel, so the new mapping must be written as a C++ mapper inside
  Ramulator (next to `mop4clxor.cpp`).
- Re-run the key comparison with several channels, in both worlds; these
  become the final reported numbers.

**Step 6 (B5). Other memory types.** LPDDR5 / DDR5: add their geometry to
`sim/dram_model.py` and repeat the main comparison, to show the idea is not
HBM-specific. LPDDR5 also matches the GB10, which links back to Step 2.
*Status (2026-11-07): **done** (see B5 above): helps on LPDDR5 (1.13x / 1.09x
prior art), neutral on DDR5. Via `sim/dram_geom.py` (checked bit-identical
against Ramulator on both).*

**Step 7. Write-up and presentation.** The story, as it stands now:
1. *Diagnosis*: LLM decode traffic has three DRAM problems; one of them
   (lock-step aliasing) appears only when concurrent streams stay in step,
   and we show exactly how much drift removes it.
2. *Design*: a short per-bank run (128 B) matched to the KV access granule,
   a row hash (v1), and a per-bank adaptive cap (AdaptiveCAP). It is applied
   per channel behind the default 32 B channel interleave. Optional: the
   region-aware policy (weight rows close after 4). Region-aware *mapping*
   helps at 1 channel only.
3. *Evidence*:
   - 16 channels, fresh seeds (B4f): 1.46x / 1.22x BPT and
     +32% / +28% over prior art, in lock step / drift.
   - 1 channel: B4b–B4e.
   - LPDDR5 +13% / +9% over prior art; DDR5 neutral (B5).
   - Real GPU (B7a): thread blocks drift, so the drift world is the
     realistic one.
4. *Limitations*:
   - Per-head KV at 16 channels, where plain RoBaRaCoCh wins.
   - Uniform random traffic.
   - The XOR version is a lock-step lottery.
   - One in-order trace frontend.
   - At 16 channels, real 128–300 B pieces are cut by the 32 B channel
     interleave (B7b).
5. *Real-system check* (B7b / B7c):
   - Real vLLM placement and routing match the synthetic traces.
   - The real attention granule is 128 B.
   - Real thread blocks drift strongly.

Step 2 can run in parallel with Step 3, since one is on real hardware and
the other is simulation only.

---

## Using the code

### Layout

```
traces/gen_trace.py     trace generator (patterns: seq, rand, chunked, kv, moe, mixed)
sim/run_one.py          one simulation -> one JSON result line
sim/sweep.py            runs an experiment config, appends to results/<part>/<exp>_*/results.csv
sim/dram_model.py       offline HBM3 address decoder + in-order row-buffer model
                        (Ramulator's mappers re-implemented bit for bit; no simulator),
                        candidate mappers (KV/KVC/KVX<run>, *X controls, row hashes
                        v1-v4), region-aware RA128<s> (B4c), multi-channel mapping
                        (*M, .I256; B4d), trace remapping
sim/dram_geom.py        the same mapper families for any geometry (B5: LPDDR5, DDR5);
                        `--selftest` checks it against dram_model on HBM3
sim/queue_b4d_b5.sh     runs B4d then B5 after B4c (launched with detached.sh)
configs/<exp>.yaml      experiment definitions
analysis/plot_<exp>.py  figures + summary.csv per experiment
analysis/common.py      shared plot style, loaders and heatmap helpers (A2 on)
analysis/b1_screen.py   offline screen of candidate mappers (no Ramulator)
sim/detached.sh         run a long job as a systemd user service (survives logout)
bench/aliasing.cu       B7a GPU microbenchmark (GB10): aligned vs shifted streams + CTA timing
bench/run_b7a.sh        builds and runs it; refuses while a Ramulator sweep is running
bench/nvbit_amcas/      B7b NVBit tool (NVBit 1.8.0, `make`): warp entry/exit + global loads, timestamped
real/log_vllm.py        B7c: log real vLLM block tables + MoE routing (OLMoE-1B-7B, ~/vllm-env)
real/analyze_log.py     B7c: statistics of those logs vs the synthetic assumptions
real/make_b7c_configs.py writes configs/b7c*.yaml (real traces + synthetic twins)
real/nvbit_vllm.py      B7b: deterministic vLLM decode workload to run under NVBit
real/analyze_nvbit.py   B7b: drift / granule / per-CTA streams from NVBit captures; writes replay traces
traces/real_log.py      replays real vLLM logs in gen_trace.py (--real-log); also --kv-layout vllm,
                        and the file / ctas patterns for captured streams
data/traces/<exp>/      generated traces (regenerable, don't commit)
results/<part>/<exp>_*/  results.csv, summary.csv, figures (index: results/README.md)
notes/log.md            lab notebook
```

### Where the results are

| experiment | config | results folder | main files |
|---|---|---|---|
| A0 sanity | `configs/a0.yaml` | `results/partA_characterisation/a0_sanity_controls/` | `a0_bandwidth.png`, `a0_rowbuffer.png` |
| A1 chunked | `configs/a1.yaml` | `results/partA_characterisation/a1_chunked_random/` | `a1_hitrate.png`, `a1_bandwidth.png` |
| A2 KV single | `configs/a2.yaml` | `results/partA_characterisation/a2_kv_single_sequence/` | `a2_heatmap.png`, `a2_order.png` |
| A3 KV batched | `configs/a3.yaml` | `results/partA_characterisation/a3_kv_batched_decode/` | `a3_heatmap.png`, `a3_vs_batch.png`, `a3_bank_heatmap.png`, `a3_window_spread.png`, `bank_stats.csv`, `window_spread.csv` |
| A4 MoE | `configs/a4.yaml` | `results/partA_characterisation/a4_moe_expert_fetch/` | `a4_heatmap.png`, `a4_vs_tokens.png` |
| A5 decode step | `configs/a5.yaml` | `results/partA_characterisation/a5_mixed_moe_decode_step/` | `a5_heatmap.png`, `a5_modes.png` |
| B1 candidates | `configs/b1.yaml` | `results/partB_proposal/b1_candidate_mappings/` | `screen.csv`, `b1_screen.png`, `b1_best.png`, `b1_fixed.csv`, `b1_adaptive.csv` |
| B2 + B3 | `configs/b2.yaml` | `results/partB_proposal/b2_head_to_head_and_ablation/` | `b2_speedup.png`, `b3_ablation.png`, `b2_per_trace.csv`, `b2_classes.csv` |
| B4a drift check | `configs/b4a.yaml` | `results/partB_proposal/b4a_lockstep_drift_check/` | `b4a_levels.png`, `b4a_jitter.png`, `b4a_levels.csv`, `b4a_per_trace.csv` |
| B4b hash fix | `configs/b4b.yaml` | `results/partB_proposal/b4b_row_hash_v2/` | `b4b_worlds.png`, `b4b_fix.png`, `b4b_worlds.csv`, `b4b_per_trace.csv` |
| B4b2 hashes v3/v4 | `configs/b4b2*.yaml` | `results/partB_proposal/b4b2_row_hash_v3_v4/` | `b4b2_worlds.png`, `b4b2_versions.png`, `b4b2_worlds.csv`, `b4b2_per_trace.csv` |
| B4c region-aware | `configs/b4c*.yaml` | `results/partB_proposal/b4c_region_aware_mapping/` | `b4c_worlds.png`, `b4c_worlds.csv`, `b4c_per_trace.csv` |
| B4d 16 channels | `configs/b4d*.yaml` | `results/partB_proposal/b4d_16_channels/` | `b4d_worlds.png`, `b4d_worlds.csv`, `b4d_per_trace.csv` |
| B4e region-aware policy | `configs/b4e*.yaml` | `results/partB_proposal/b4e_region_aware_policy/` | `b4e_worlds.png`, `b4e_worlds.csv`, `b4e_per_trace.csv` |
| B4f final 16 channels | `configs/b4f*.yaml` | `results/partB_proposal/b4f_16ch_final_confirmation/` | `b4f_worlds.png`, `b4f_worlds.csv`, `b4f_per_trace.csv` |
| B5 LPDDR5 / DDR5 | `configs/b5*.yaml` | `results/partB_proposal/b5_lpddr5_ddr5/` | `b5_worlds.png`, `b5_worlds.csv`, `b5_per_trace.csv` |
| B7b real kernels (NVBit) | `configs/b7b*.yaml` | `results/partB_proposal/b7b_real_kernels_nvbit/` | `b7b.png`, `b7b_per_trace.csv`, `nvbit_*.csv` |
| B7c real vLLM inputs | `configs/b7c*.yaml` | `results/partB_proposal/b7c_real_vllm_inputs/` | `b7c_worlds.png`, `b7c_worlds.csv`, `log_stats.csv` |
| B7a GB10 bench | `bench/run_b7a.sh` | `results/partB_proposal/b7a_gb10_lockstep_bench/` | `b7a_bandwidth.png`, `b7a_timing.png`, `b7a_summary.csv` |

Every folder also has `results.csv` (one row per simulation), `summary.csv`
(mean and std over seeds) and `sweep.log`.

### Setup

Uses the Ramulator2 checkout and venv in `~/ramulator2` (commit `c6c7a5d`,
plus the AdaptiveCAP policy).

```
source ~/ramulator2/ramulator2-venv/bin/activate
```

### Running an experiment

```
python sim/sweep.py configs/a0.yaml --jobs 18   # restartable: finished runs are skipped
python analysis/plot_a0.py
```

Long sweeps should run detached, so closing VS Code / the terminal or
logging out does not kill them (needs `loginctl enable-linger`, already on):

```
sim/detached.sh amcas-b4b results/partB_proposal/b4b_row_hash_v2/sweep.log python sim/sweep.py configs/b4b.yaml --jobs 18
systemctl --user status amcas-b4b      # or: tail -f results/partB_proposal/b4b_row_hash_v2/sweep.log
```

To rerun from scratch, delete `results/<part>/<exp>_*/results.csv`. Traces are reused
if they exist in `data/traces/<exp>/`. Adding traces to a config and rerunning
the sweep only simulates the new ones.

Runs take 4–90 s each (low-bandwidth configs simulate many more cycles); at
18 jobs, A2 (486 runs) takes about 10 minutes and B2 about an hour.

To decode addresses or check a trace without Ramulator:

```
python sim/dram_model.py --mapper MOP4CLXOR --decode 0 32 64 96
python sim/dram_model.py --mapper RoBaRaCoCh --trace data/traces/a1/c4K_s0_r32.trace
```

### Conventions

- **Request size.** Patterns are written in 64 B lines (what a GPU L2 asks
  for), and each line is split into DRAM-sized requests: 32 B for HBM3 and
  LPDDR5, 64 B for DDR5 and DDR4. `run_one.py` refuses a trace made for the
  wrong size.
- **DRAMs** (`run_one.DRAMS`): `hbm3` = HBM3_16Gb_8hi @ 6400 (HBM34
  controller); `lpddr5` = LPDDR5_16Gb_x16 @ 6400 (LPDDR5 controller);
  `ddr5` = DDR5_16Gb_x8 @ 4800AN, one 32-bit sub-channel (GenericDDR);
  `ddr4` for debugging. All with FRFCFS; LPDDR5 / DDR5 with all-bank refresh.
- **Row policies.** `Open`; `Closed` = Ramulator `ClosedCAP(cap=1)`, which
  precharges after each access unless a ready row hit is issued first;
  `ClosedCAP<n>` = close after n accesses to the bank (`ClosedCAP4` is
  Ramulator's default). `Adaptive` / `Adaptive<lo>_<hi>` = AdaptiveCAP, a per-bank
  cap on a doubling ladder (default 4/8/16) trained on premature and early
  closes. Its C++ source is `src/ramulator/controller/rowpolicy/impl/adaptive_cap.cpp`
  in `~/ramulator2` (rebuild with `cmake --build ~/ramulator2/build`); it is
  not yet committed there (untracked), so keep a backup. Its
  counters appear as `pol_*` columns in results.
- **Candidate mappers.** Any mapper in `sim/dram_model.MAPPERS` that is not a
  Ramulator mapper (e.g. `KVX128`, `MOP4CLXORX`) can be listed in a config.
  `sweep.py` writes a remapped copy of each trace (`data/traces/<exp>/remap/`)
  whose addresses RoBaRaCoCh decodes exactly as the candidate would, and
  `run_one.py` simulates it under RoBaRaCoCh. Checked bit-identical against
  Ramulator's native MOP4CLXOR on one HBM3 channel, on 4 and 16 HBM3 channels
  (the channel mapper, CacheLineInterleave, is a pure bit slice; the remap
  encodes the channel too), and on LPDDR5 and DDR5 (via `sim/dram_geom.py`,
  which also reproduces a Ramulator quirk: MOP4CLXOR XORs leftover column bits
  into the row on those geometries). Region-aware mappers read their regions
  from the trace meta. Remapped files are named
  `<trace>.<mapper>[.c<channels>][.<dram>].trace`.
- **Several channels.** The trace frontend issues one request per tick; with
  N > 1 channels it ticks N times per memory cycle (`run_one.py`), otherwise it
  caps the whole system at ~2 channels' worth (measured: 16 channels gave
  102 GB/s at 1:1 vs 542 GB/s at 16:1 on a sequential trace). One channel
  keeps the original 1:1 setting, so earlier results are unchanged.
- **Metrics.** hit/miss/conflict rate = share of DRAM accesses;
  `acc_per_act` = accesses per row activation; `bw_MBps` summed over channels;
  `avg_read_lat_cyc` includes queueing, because the trace frontend issues
  requests as fast as the controller accepts them.
- **Seeds.** Every random pattern runs with three seeds; summaries report mean
  and std. Each design decision is judged on seeds it was not chosen on: 0–2
  (Part A, B1, B2), 3–5 (B4b), 6–8 (B4b2, row hash), 9–11 (B4c, region-aware),
  12–14 (B4d and B5, final numbers).
- **Jitter.** `--skew-bytes` / `--drift` in `gen_trace.py` take concurrent
  streams out of lock step (B4a). They use their own random generator, so a
  jittered trace reads the same blocks and experts as the unjittered trace
  with the same seed. With both at 0 (the default) traces are byte-identical
  to those made before the option existed.
