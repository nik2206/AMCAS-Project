# Lab notebook

## 2026-10-27 — A0: sanity / controls

**Setup.** HBM3 `HBM3_16Gb_8hi` @ 6400 Mbps, 1 channel (2 pseudo-channels),
HBM34 controller, FRFCFS, per-bank refresh. 1M 64 B line reads per trace,
split into 2M 32 B DRAM requests. Footprint 256 MiB. Seeds 0–2.
Config: `configs/a0.yaml`. Results: `results/a0/`.

**Results (mean of 3 seeds; std is negligible everywhere).**

| trace | mapper | policy | hit | miss | conflict | BW (GB/s) |
|---|---|---|---|---|---|---|
| seq | RoBaRaCoCh | Open | 96.5% | 3.5% | 0.1% | 14.9 |
| seq | RoBaRaCoCh | Closed | 49.7% | 50.3% | 0 | 4.2 |
| seq | ChRaBaRoCo | Open | 96.9% | 0.1% | 3.1% | 8.1 |
| seq | ChRaBaRoCo | Closed | 49.7% | 50.3% | 0 | 1.4 |
| seq | MOP4CLXOR | Open | 95.5% | 1.6% | 2.9% | **33.7** |
| seq | MOP4CLXOR | Closed | 44.7% | 55.3% | 0 | 19.5 |
| rand | RoBaRaCoCh | Open | 47.1% | 5.5% | 47.4% | 15.9 |
| rand | RoBaRaCoCh | Closed | 43.3% | 56.7% | 0 | **21.5** |
| rand | ChRaBaRoCo | Open | 48.6% | 2.0% | 49.5% | 11.9 |
| rand | MOP4CLXOR | Open | 0% | 3.3% | 96.7% | 12.1 |
| rand | MOP4CLXOR | Closed | 0% | 100% | 0 | 13.8 |

(ClosedCAP4 matches Open on rand and sits between Open and Closed on seq; see `summary.csv`.)

**Sanity checks passed.**
- seq + Open → ~96% hits for every mapper.
- rand + Closed removes all conflicts (they become misses), and on
  RoBaRaCoCh raises bandwidth 15.9 → 21.5 GB/s. That is the textbook result.

**Things learned (important for later experiments).**
1. *Hit rate alone is misleading.* On seq all three mappers get ~96% hits, but
   bandwidth differs 4×: MOP4CLXOR 33.7, RoBaRaCoCh 14.9, ChRaBaRoCo 8.1 GB/s
   (peak per channel is 51.2). The difference is bank/pseudo-channel
   parallelism, not locality. Always report hit rate *and* bandwidth.
2. *"Random" hit rate is ~50%, not 0%,* for RoBaRaCoCh/ChRaBaRoCo because each
   64 B line is two 32 B HBM3 requests in the same row; the second half hits.
   So for HBM3, 50% is the floor for line-random traffic with these mappers.
3. *MOP4CLXOR gets 0% hits on random lines.* In this Ramulator version it keeps
   only 128 B (4 × 32 B columns) contiguous, then XORs the *column* bits into the
   bank/pseudo-channel bits (the code comment says row bits). So the two
   halves of a 64 B line go to different banks. This is great for parallelism on
   streams, but no locality survives below ~128 B chunks. Verify by decoding a
   few addresses (offline mapper model) before relying on it.
4. *ChRaBaRoCo + Closed on seq = 1.4 GB/s.* A sequential stream stays in one
   bank, so every access pays ACT+PRE in that one bank (tRC-bound). This is the
   worst case and a useful lower bound.
5. `Closed` (ClosedCAP cap=1) still gets ~45–50% hits on seq: if a row hit is
   already queued and ready, FRFCFS issues it before the precharge. This is
   "close unless the next request is a ready hit", not a strict closed page.

**Next.** A1 (chunked-random sweep). Expect the hit-rate and bandwidth curves
per mapper to bend at different chunk sizes: ~128 B for MOP4CLXOR, larger
for RoBaRaCoCh.

## 2026-10-30 — A1: chunked-random

**Setup.** Same system as A0 (HBM3, 1 channel, HBM34, FRFCFS). Trace: read one
C-aligned chunk of C bytes start to end, then jump to a uniformly random chunk;
C = 64 B … 64 KB (11 sizes). 1M 64 B lines per trace (2M 32 B requests), 256 MiB
footprint, seeds 0–2, 297 runs. Config: `configs/a1.yaml`. Results and figures:
`results/a1/` (`a1_hitrate.png`, `a1_bandwidth.png`, `summary.csv`).

**New tool: offline mapper model** (`sim/dram_model.py`). Re-implements the three
Ramulator mappers bit for bit for HBM3_16Gb_8hi (per channel: 2 PC x 2 SID x 4 BG
x 4 banks = 64 banks, 16K rows, 32 columns of 32 B, so **one row = 1 KB**), plus an
in-order open-page row-buffer model. It matches Ramulator's Open hit rate on the
A0 traces within ~3 points (FRFCFS reordering explains the gap). Decoded layouts,
LSB -> MSB, in 32 B units:
- RoBaRaCoCh: Col(5) · PC · SID · BG(2) · BA(2) · Row(14). 1 KB per bank row, then the next bank.
- ChRaBaRoCo: Col(5) · Row(14) · BA · BG · SID · PC. **A 256 MiB footprint only
  ever touches 16 of the 64 banks (PC0, SID0)**; a sequential stream stays in one
  bank for 16 MB. This is why ChRaBaRoCo is slow everywhere.
- MOP4CLXOR: Col[1:0] · PC · SID · BG · BA · Col[4:2] · Row, then column bits are
  XOR-ed into PC, SID, BG, BA (low bits first). Verified A0 finding 3: the two
  32 B halves of a 64 B line land in different pseudo-channels (0x00 -> bank 0,
  0x20 -> bank 32).

**Results (mean of 3 seeds; std < 1%).**

| C | RoBaRaCoCh Open hit / BW | MOP4CLXOR Open hit / BW | MOP4CLXOR CAP4 hit / BW | best (mapper, policy): BW |
|---|---|---|---|---|
| 64 B | 47% / 15.9 | 0% / 12.1 | 0% / 12.1 | RoBaRaCoCh Closed: 21.5 |
| 128 B | 73% / 16.0 | 0% / 12.1 | 0% / 12.1 | RoBaRaCoCh CAP4: 25.3 |
| 256 B | 87% / 16.1 | 47% / 16.9 | 47% / 16.9 | MOP4CLXOR Closed: 22.8 |
| 512 B | 93% / 16.0 | 73% / 18.1 | 74% / 27.4 | MOP4CLXOR CAP4: 27.4 |
| 1 KB | 97% / 15.4 | 74% / 19.0 | 74% / 29.2 | MOP4CLXOR CAP4: 29.2 |
| 4 KB | 97% / 17.3 | 74% / 20.5 | 74% / 32.4 | MOP4CLXOR CAP4: 32.4 |
| 16 KB | 97% / 15.3 | 86% / 26.2 | 75% / 33.9 | MOP4CLXOR CAP4: 33.9 |
| 64 KB | 97% / 14.9 | 96% / 33.7 | 75% / 33.7 | MOP4CLXOR Open/CAP4: 33.7 |

(BW in GB/s; channel peak 51.2.)

**Findings.**
1. *The hit-rate knee is the row size, and it is fully explained by the mapping.*
   RoBaRaCoCh/ChRaBaRoCo under Open follow 1 − 32 B/C up to C = 1 KB (predicted
   50/75/88/94/97%, measured 47/73/87/93/97%), then stay flat. MOP4CLXOR gives
   each of the 64 banks exactly 4 x 32 B of a row per 8 KB, so: 0% below 256 B,
   50% at 256 B, a 75% plateau from 512 B to 8 KB, then 87.5/94/97% at
   16/32/64 KB (measured 47, 74, 86/93/96%). It needs a **64 KB** chunk for full
   row locality.
2. *Hits do not buy bandwidth on RoBaRaCoCh.* Its Open hit rate rises 47% -> 97%
   from 64 B to 1 KB, but bandwidth stays flat at 15–17 GB/s. A chunk of ≤ 1 KB
   sits in one bank, so its back-to-back reads are spaced by tCCD_L (4 tCK =
   2.5 ns per 32 B, about 12.8 GB/s per bank group). Likely cause, not yet proven:
   this is bank-group serialisation, not row misses.
3. *MOP4CLXOR + ClosedCAP4 is the best baseline for every C ≥ 512 B* (27–34 GB/s),
   well above MOP4CLXOR + Open (18–20 GB/s at 512 B–8 KB, with 23% conflicts).
   The reason is that CAP4 closes the row after exactly 4 accesses, which is
   exactly the per-bank run that MOP4CLXOR produces, so the row is precharged
   just in time. **A row policy whose "keep open" count matches the per-bank run
   length wins.** This directly motivates proposal (B).
4. Small chunks (64–128 B) are best served by RoBaRaCoCh with Closed/CAP4
   (21–25 GB/s), because MOP4CLXOR destroys all locality below 256 B.
5. Closed (cap = 1) is the worst choice for C ≥ 1 KB on RoBaRaCoCh/ChRaBaRoCo
   (1.4–4.2 GB/s). ChRaBaRoCo bandwidth falls as C grows past 1 KB because
   consecutive rows are in the same bank.
6. *No baseline exceeds 34 GB/s (66% of peak) at any chunk size.* None of them
   gives both full row locality and bank-group/pseudo-channel spread for
   256 B–16 KB chunks, which is the KV-block range.

**Implication for the proposal.** A mapping that keeps a run of r x 32 B per bank
row (r matched to the access granule, e.g. 256 B = 8 x 32 B for a per-head slice)
and rotates consecutive runs across PC / SID / BG, combined with a row policy
that closes after r accesses, should get near-RoBaRaCoCh hit rates together with
near-MOP4CLXOR (or better) parallelism.

## 2026-10-30 — A2: single-sequence paged KV read

**Setup.** HBM3 as before. Trace generator pattern `kv`: vLLM-style per-layer KV
cache. Each layer has a K region and a V region, each an array of blocks
`[block_size, 8 heads, 128 dim]` fp16, so one block is block_size x 2 KB. Four
layers of 64 MB each fill the 256 MiB footprint, and the block table is shared
across layers. One sequence of 4096 tokens; one decode step reads every layer's
blocks, and steps repeat until 1M lines. Swept: block size 8/16/32 tokens
(16/32/64 KB blocks); allocation contiguous / fragmented (random extents of 4
blocks) / scattered (random blocks); read order:
- `whole`: per block, K block then V block, start to end;
- `per_head`: head by head, each block's 256 B slice per token at a 2 KB stride (K then V).

18 traces x 3 seeds x 9 = 486 runs. Config `configs/a2.yaml`; figures
`results/a2/a2_heatmap.png` (everything) and `a2_order.png`.

**Results (GB/s, mean of 3 seeds; scattered allocation; std < 1%).**

| order | block | RoBaRaCoCh Open (hit) | MOP4CLXOR Open (hit) | MOP4CLXOR Closed | MOP4CLXOR CAP4 (hit) |
|---|---|---|---|---|---|
| whole | 8 | 15.7 (97%) | 26.3 (86%) | 19.3 | **33.9** (75%) |
| whole | 16 | 16.0 (97%) | 30.4 (92%) | 19.0 | **34.0** (75%) |
| whole | 32 | 14.9 (96%) | 33.7 (96%) | 19.6 | **33.7** (75%) |
| per_head | 8 | 17.0 (87%) | 20.6 (49%) | **24.0** | 20.6 (49%) |
| per_head | 16 | 18.0 (87%) | 21.4 (49%) | **25.2** | 21.4 (49%) |
| per_head | 32 | 16.8 (87%) | 26.3 (74%) | 25.2 | **32.4** (74%) |

ChRaBaRoCo stays at 1.4–8.4 GB/s everywhere and touches only 8 (contiguous) or
16 banks.

**Findings.**
1. *Block-table allocation does not matter for DRAM.* Contiguous, fragmented
   and scattered tables give the same hit rate and bandwidth to within 1 GB/s,
   because a block (≥ 16 KB) is much larger than a 1 KB row. A whole-block KV
   read behaves exactly like A1's chunked-random trace with C = block bytes. So
   paging fragmentation is *not* the problem; the problem is what happens
   inside a block.
2. *Block size only matters for MOP4CLXOR + Open* (26.3 / 30.4 / 33.7 GB/s for
   B = 8/16/32), since MOP4CLXOR needs a 64 KB-aligned chunk to fill a row in
   every bank. With CAP4 it is 34 GB/s regardless.
3. *Per-head read order is the real penalty.* A per-head kernel reads 256 B
   granules at a 2 KB stride. RoBaRaCoCh falls to 87% hits (exactly 1 − 32/256),
   and MOP4CLXOR falls to 49% (B = 8/16) or 74% (B = 32). The best achievable
   bandwidth drops from 34.0 to 25.2 GB/s (−26%) for B = 8/16.
   Decoding shows why: under MOP4CLXOR, consecutive tokens of one head go to
   16 different (bank group, bank) pairs, and each 256 B granule is split over 4
   (PC, SID) banks, so every bank-row visit is just 2 x 32 B. With B = 32, the
   64 KB block is a full MOP4CLXOR row-set, so two tokens share each bank-row (4
   accesses, 75%).
4. *The best policy is again the one whose cap equals the per-bank run length.*
   Run = 2 accesses (MOP4CLXOR, per-head, B ≤ 16) -> Closed (cap 1, plus the ready
   second hit) is best. Run = 4 (MOP4CLXOR whole, or per-head B = 32) -> CAP4 is
   best. Run = 32 (RoBaRaCoCh whole) -> Open is best. This is the second
   independent confirmation of A1 finding 3: **a fixed policy is right for only
   one run length, and KV access has several** (2, 4, 8, 32 depending on mapper,
   order and block size). This is the case for proposal (B).
5. *RoBaRaCoCh has high hit rates but low bandwidth again* (15–18 GB/s with
   87–97% hits): each granule sits in one bank group and is limited by tCCD_L.
6. Best baseline for KV reads: MOP4CLXOR + CAP4 (whole) at 34 GB/s = 66% of peak;
   per-head 24–32 GB/s = 47–63% of peak. There is 1/3 to 1/2 of the channel left
   on the table.

## 2026-10-30 — A4: MoE expert-weight fetch

**Setup.** HBM3 as before. Generator pattern `moe`: each expert's weights are one
contiguous region of footprint / E bytes (so aligned to its own size). Each step,
T tokens each pick top-k distinct experts (uniform, or Zipf s = 1.2 over a random
popularity order); the active experts' weights are then streamed together,
interleaved round-robin at 1 KB. Shapes: 8 experts top-2 (32 MB each,
Mixtral-like) and 64 experts top-8 (4 MB each, OLMoE/Qwen-MoE-like);
T = 1/4/16/64. 16 traces x 3 seeds x 9 = 432 runs. Config `configs/a4.yaml`;
figures `results/a4/a4_heatmap.png`, `a4_vs_tokens.png`.

**Results (GB/s, mean of 3 seeds).** N = mean number of experts active per step
(Monte Carlo from the same routing rule).

| shape | T | N (uniform / zipf) | RoBaRaCoCh Open | MOP4CLXOR Open | MOP4CLXOR CAP4 (hit) |
|---|---|---|---|---|---|
| E8 top-2 | 1 | 2 / 2 | 13.5 | 16.8 | **24.5** (71%) |
| E8 top-2 | 4 | 5.4 / 4.6 | 9.2 / 10.2 | 13.8 / 15.0 | **19.2 / 20.5** |
| E8 top-2 | ≥ 16 | 8 | 8.6 | 13.7 | **19.2** (74%) |
| E64 top-8 | 1 | 8 / 8 | 8.6 | 13.7 | **19.2** (74%) |
| E64 top-8 | 4 | 27 / 20 | 8.4 | 15.7 | **17.7 / 18.1** |
| E64 top-8 | ≥ 16 | 40–64 | 8.2–8.3 | 15.8–16.2 | **17.3–17.4** |

(For comparison, one stream = A0 seq: 14.9 RoBaRaCoCh Open, 33.7 MOP4CLXOR Open.)

**Findings.**
1. *Only the number of concurrent streams matters.* Configurations with the same
   number of active experts give bit-identical results (E8 with T ≥ 16 and E64
   with T = 1 are both 8 streams: 19.19 GB/s, std 0). Expert bases are aligned
   far above the bank bits, so DRAM sees "N streams in lock step" and cannot
   tell which experts they are. Routing skew (Zipf) only helps by lowering N.
2. *Bandwidth falls steeply with N and saturates by N ≈ 8.* Best baseline
   (MOP4CLXOR + CAP4): 33.7 (N = 1) -> 24.5 (N = 2) -> 19.2 (N = 8) -> 17.4 GB/s
   (N ≈ 64), i.e. 34–48% of peak once more than one expert is active. RoBaRaCoCh
   Open: 14.9 -> 13.5 -> 8.6 -> 8.2.
3. *It is not a locality problem.* Hit rates stay at 96–97% (RoBaRaCoCh Open) and
   71–74% (MOP4CLXOR CAP4) at every N. The offline model shows that every
   64-request window touches 1 of 16 bank-group units and one pseudo-channel
   under RoBaRaCoCh (8 of 16 under MOP4CLXOR), whatever N is. This is the same
   **lock-step aliasing** as in A3: all streams are at the same offset within
   their size-aligned region, and the bank bits come from that offset.
4. MoE weight streaming is the worst of the LLM patterns so far for the
   baselines, even though each stream on its own is perfectly sequential.

**Caveats (for B4).** (a) Expert sizes here are powers of two. Real ones are not
(Mixtral: 3 x 4096 x 14336 x 2 B ≈ 336 MiB), which offsets the streams'
bank bits from each other and should soften the aliasing. Rerun with real
sizes. (b) Streams advance in strict lock step; real CTAs drift, so add jitter
to the interleave. (c) Expert weights are streamed whole, with no tiling.

## 2026-10-30 — A3: batched decode

**Setup.** HBM3 as before. Pattern `kv` with B = 1/4/16/64 sequences of 256
tokens each, block size 16 (32 KB blocks), block tables drawn at random from one
shared pool (B = 64 fills it; at B = 64 the 1M-line trace covers exactly layer 0).
The sequences' reads are interleaved round-robin, as a proxy for concurrent
CTAs: at 1 KB first, then at 256 B (`_i256`), because 1 KB is exactly one
RoBaRaCoCh row and hides inter-sequence interference for that mapper. Orders
`whole` and `per_head` as in A2. 14 traces x 3 seeds x 9 = 378 runs. Config
`configs/a3.yaml`; figures `results/a3/a3_heatmap.png`, `a3_vs_batch.png`,
`a3_bank_heatmap.png`, `a3_window_spread.png`.

**New metric: short-term spread** (`dram_model.window_spread`): how many of the
16 bank-group units (PC x SID x BG) and of the 2 pseudo-channels each window of 64
consecutive requests touches. The per-bank totals cannot show this.

**Results (GB/s, mean of 3 seeds; hit rate in brackets).**

| order | interleave | B | RoBaRaCoCh Open | MOP4CLXOR Open | MOP4CLXOR Closed | MOP4CLXOR CAP4 | best |
|---|---|---|---|---|---|---|---|
| whole | – | 1 | 16.3 (97%) | 30.4 (92%) | 19.4 | **34.1** (75%) | 34.1 |
| whole | 1 KB | 4 | 10.4 (96%) | 16.8 (72%) | 15.6 | **23.9** | 23.9 |
| whole | 1 KB | 64 | 9.0 (96%) | 17.9 (73%) | 13.8 | **22.0** | 22.0 |
| whole | 256 B | 4 | 9.6 (92%) | 11.4 (58%) | **13.3** | 13.2 | 13.3 |
| whole | 256 B | 64 | 7.0 (87%) | 9.0 (49%) | **9.4** | 9.0 | 9.4 |
| per_head | – | 1 | 17.8 (87%) | 21.5 (49%) | **25.2** | 21.5 | 25.2 |
| per_head | 1 KB | 64 | 14.6 (86%) | 16.3 (48%) | **18.2** | 16.3 | 18.2 |
| per_head | 256 B | 64 | 7.1 (86%) | 8.9 (49%) | **9.4** | 8.9 | 9.4 |

Short-term spread (offline model, bank-group units of 16 per 64 requests):

| trace | RoBaRaCoCh | MOP4CLXOR |
|---|---|---|
| whole B = 1 | 2 (both PCs) | 16 |
| whole B ≥ 4, 1 KB | **1 (one PC)** | 8 |
| whole B ≥ 4, 256 B | **1 (one PC)** | 4 |
| per_head B = 1 | 8 (one PC) | 8 |
| per_head B ≥ 16, 256 B | **1** | 4 |

**Findings.**
1. *Batching costs 36–72% of bandwidth with hardly any change in hit rate.* Best
   whole-block bandwidth goes 34.1 -> 22.0 GB/s (1 KB interleave) and 34.1 ->
   9.4 GB/s (256 B interleave) from B = 1 to 64. RoBaRaCoCh keeps 87–96% hits
   while falling to 7–9 GB/s. Most of the loss is there by **B = 4**, so it comes
   from mixing *any* independent streams, not from having many.
2. *Root cause: lock-step aliasing.* Every baseline mapper takes its PC / SID /
   BG / bank bits from the low address bits, which for a KV read are the offset
   *inside* a block. Concurrent CTAs walk their blocks in step (offset 0, then
   1 KB, …), so all B sequences read the same pseudo-channel and bank group at the
   same moment: under RoBaRaCoCh every 64-request window touches 1 of 16 units
   and one PC. Bandwidth then caps at about one bank group's tCCD_L rate on half
   the channel. The values are exact integers with no spread, as expected for a
   deterministic alignment effect.
3. *Total per-bank load stays balanced* (max/mean 1.0–1.02 for RoBaRaCoCh and
   MOP4CLXOR), and conflicts are spread evenly over all banks (no hot bank).
   The imbalance is in time, not in space. So "spread blocks across banks" is
   already true over the whole trace; what is missing is spreading *concurrent*
   blocks across banks at the same moment. That is precisely what XOR-ing the
   block ID (high bits) into the bank bits does, so proposal (A) targets the
   right thing, just for a more specific reason than first thought.
4. *Fine interleaving destroys locality, and FRFCFS does not recover it.* At 256 B
   interleave, RoBaRaCoCh Open gets 87% hits in Ramulator, the same as the
   in-order model (88%), and MOP4CLXOR 49% (model 50%). The scheduler's window
   is too small to regroup row hits across sequences.
5. *Best policy follows the per-bank run length again*: CAP4 for MOP4CLXOR with a
   4-access run (whole, 1 KB), Closed for a 2-access run (256 B, per-head).
6. ChRaBaRoCo uses 4–16 of 64 banks (max/mean load up to 16) and is always worst.

## 2026-10-30 — Part A (A0–A4) summary: root causes

Best baseline bandwidth per access class (one HBM3 channel, peak 51.2 GB/s):

| access class | best baseline | GB/s | % of peak |
|---|---|---|---|
| sequential (A0) | MOP4CLXOR Open/CAP4 | 33.7 | 66% |
| single-seq KV, whole block (A2) | MOP4CLXOR CAP4 | 34.0 | 66% |
| single-seq KV, per head (A2) | MOP4CLXOR Closed | 25.2 | 49% |
| batched KV, 1 KB interleave (A3) | MOP4CLXOR CAP4 | 22.0 | 43% |
| batched KV, 256 B interleave (A3) | MOP4CLXOR Closed | 9.4 | 18% |
| MoE fetch, ≥ 2 experts (A4) | MOP4CLXOR CAP4 | 17.4–24.5 | 34–48% |

Root causes, and whether each needs a mapping or a policy change:
- **R1, lock-step aliasing (mapping).** Concurrent streams (batched sequences,
  active experts) sit at the same offset in size-aligned regions, and the bank
  bits come only from that offset, so they collide on one PC / bank group. This
  is the largest effect (−36% to −72%). Fix: hash bits *above* the block or region
  (block ID, row bits) into PC / SID / BG / bank. This is proposal (A).
- **R2, granule vs row-run mismatch (mapping).** RoBaRaCoCh keeps a whole 1 KB
  row in one bank group (97% hits, but tCCD_L-bound at ~16 GB/s). MOP4CLXOR
  spreads every 32 B (great parallelism, but 0% locality below 256 B and a full
  row only at 64 KB). The KV granule is 256 B (per head) to 2 KB (per token).
  Fix: keep one granule-sized run (e.g. 8 x 32 B = 256 B) per bank row, and
  rotate consecutive runs across PC / BG.
- **R3, run length varies (policy).** The per-bank run length is 2, 4, 8 or 32
  accesses depending on mapper, read order and block size, and the best fixed
  policy is always the one whose cap matches it (Closed for 2, CAP4 for 4, Open
  for 32). The wrong fixed policy costs 10–45%. Fix: a policy that closes after
  the run (count/stream-aware), i.e. proposal (B), or a mapping that fixes the
  run length so that a known cap suits it.
- **Not a cause:** block-table fragmentation / allocation (A2, < 1 GB/s
  effect), bank load imbalance over the whole trace (max/mean ≈ 1), routing skew
  in MoE (matters only via the number of active experts).
- ChRaBaRoCo is dominated everywhere (uses 4–16 banks). Keep it only as a
  lower bound.

**Decision for Part B: change both, mapping first.** R1 + R2 are mapping problems
and explain most of the gap. R3 is a policy problem whose size depends on the
mapping chosen. The B3 ablation must separate them. First candidate for B1: LSB ->
MSB Col[2:0] (256 B run) · PC · SID · BG · Col[4:3] · BA · Row, with PC / SID / BG /
BA XOR-ed with low row bits (which, for KV, change with the block ID), and a row
policy that closes after 8 accesses. Check it first in the offline model
(window spread + in-order hit rate), then in Ramulator.

**Open caveats to carry into B4:** strict lock-step interleaving (add jitter),
power-of-two expert sizes, one channel only (CacheLineInterleave channel bits
will interact with R1), and A5 (mixed decode step) is not run yet.

## 2026-10-30 — A5: mixed MoE decode step

**Setup.** HBM3 as before, footprint 512 MiB. Generator pattern `mixed`: one
OLMoE-1B-7B-like decoder layer per step (d = 2048, 16 KV heads x 128, 64
experts top-8, 12 MB per expert, 32 MB of attention weights). All sizes and
the context length are scaled by 1/32 so a layer fits in a 1M-line trace
(attention 1 MB, expert 384 KB, ctx 1K -> 32 tokens); every stream is still far
longer than a 64 KB row-set. Per layer:
1. attention weights, read by 8 CTA panels at once (as a GEMV does);
2. KV reads of the batch (block 16, scattered, whole-block);
3. the active experts' weights.

Modes: `serial` (the three phases are separate kernels, one after another) and
`overlap` (all streams at once, as in two-micro-batch overlap or weight
prefetch). Byte shares at B = 1 are attention 25%, KV 6%, MoE 69%, which
matches the unscaled model (23/6/70). B = 1/16/64 at ctx 1K, B = 16 at ctx 8K,
and B = 16 at 256 B interleave: 10 traces x 3 seeds x 9 = 270 runs. Config
`configs/a5.yaml`; figures `results/a5/a5_heatmap.png`, `a5_modes.png`.

**Results (GB/s, mean of 3 seeds).**

| mode | shape | RoBaRaCoCh Open | MOP4CLXOR Open | MOP4CLXOR Closed | MOP4CLXOR CAP4 |
|---|---|---|---|---|---|
| serial | B1 ctx1K | 8.8 (97%) | 14.2 | 11.4 | **19.5** (74%) |
| serial | B16 ctx1K | 8.3 | 15.9 | 10.3 | **17.6** |
| serial | B64 ctx1K | 8.3 | 16.0 | 10.1 | **17.4** |
| serial | B16 ctx8K | 8.4 | 15.8 | 10.5 | **17.8** |
| serial | B16 ctx1K, 256 B | 4.1 (88%) | 5.5 | **5.6** | 5.5 |
| overlap | B1 ctx1K | 8.6 | 14.5 | 10.7 | **17.9** |
| overlap | B16 ctx1K | 8.2 | 16.2 | 10.1 | **17.3** |
| overlap | B64 ctx1K | 8.2 | 16.3 | 10.1 | **17.3** |
| overlap | B16 ctx8K | 8.3 | 16.1 | 10.3 | **17.6** |
| overlap | B16 ctx1K, 256 B | 4.1 | 5.4 | **5.4** | 5.4 |

RoBaRaCoCh + Closed is 1.4–1.6 GB/s everywhere.

**Findings.**
1. *A full decode step gets 34–38% of peak on the best baseline* (MOP4CLXOR +
   CAP4, 17.3–19.5 GB/s), and only 11% (5.4–5.6 GB/s) with 256 B interleaving.
   This is below every single-phase result of A2–A4.
2. *Batch size, context length and serial vs overlap hardly matter* (spread
   ≤ 2.2 GB/s at 1 KB interleave). Even B = 1 is stuck at 19.5 GB/s, far
   below a single sequential stream (33.7). The reason is that *every* phase of
   a decode step is already multi-stream: the attention GEMV reads 8
   size-aligned panels at once, and MoE streams ≥ 8 experts. So the whole step
   sits in the lock-step-aliased regime of A3/A4, and overlapping phases only
   adds more aliased streams.
3. *New: R1 also hits the dense weight GEMV*, not only batched KV and MoE. Any
   multi-CTA read of a power-of-two-partitioned tensor is affected. This widens
   the case for proposal (A).
4. As in A1–A4, hit rates stay high (RoBaRaCoCh 97%, MOP4CLXOR CAP4 74%), so
   the loss is parallelism, not locality, and the best policy is CAP4 (run = 4)
   for MOP4CLXOR, or Closed at 256 B interleave (run = 2).

**Part A is complete (A0–A5).** The root-cause list of A4/A3 stands; A5 adds
that R1 applies to dense multi-CTA weight reads as well.

**Note on caveat (a) of A4.** Real expert sizes are not powers of two but have
large power-of-two factors: Mixtral 3 x 4096 x 14336 x 2 B = 21 x 2^24 (16 MiB
aligned), OLMoE 12 MiB = 3 x 2^22 (4 MiB aligned). Both are aligned far above
the 64 KB bank row-set, so the aliasing is expected to persist on real shapes.

## 2026-10-30 — B1: prototype candidate mappings (offline + first Ramulator check)

**Tooling.**
- `sim/dram_model.py` now has a family of candidate mappers (`make_kv_mapper`),
  baseline+hash controls (`with_row_hash`), an encoder back to RoBaRaCoCh
  addresses (`encode_robaracoch`), and `remap_trace`.
- **Remap trick:** RoBaRaCoCh is a pure bit-slice mapper, so a trace whose
  addresses are rewritten to `encode_robaracoch(decode(a, M))` and simulated
  under RoBaRaCoCh behaves exactly like mapper M (one channel). Validated
  against native MOP4CLXOR on 3 cases (A1 C=4K Open and CAP4, A3 B64 256 B
  Open): hits, misses, conflicts, cycles and bandwidth are **bit-identical**.
  Candidate mappings therefore run in Ramulator with no C++ changes.
  `sweep.py` remaps automatically for any non-Ramulator mapper (into
  `data/traces/<exp>/remap/`); `run_one.py` refuses a trace remapped for a
  different mapper.
- Every candidate is checked to be a bijection over the whole 1 GiB channel
  (all 2^25 transaction addresses).
- `run_one.py` accepts any `ClosedCAP<n>` policy (close after n accesses).

**Candidate family** (LSB -> MSB, 32 B units): `Col[run] · PC · SID · BG · Col[rest] · BA · Row`
- `KV<r>`: a run of r bytes per bank-row visit, consecutive runs rotated over
  PC -> SID -> BG (16 bank-group units). Targets R2.
- `KVC<r>`: + column bits above the run XOR-ed into BG and bank bits into PC /
  SID, so strided reads (per-head, 2 KB stride) also rotate.
- `KVX<r>`: + a 6-bit XOR-fold of the row XOR-ed into BG, BA, SID, PC. Targets R1.
- Controls `RoBaRaCoChX` / `MOP4CLXORX`: baseline + the same row hash, i.e.
  classic permutation-based interleaving (Zhang et al., MICRO 2000).

**Offline screen** (`analysis/b1_screen.py` -> `results/b1/screen.csv`,
`b1_screen.png`; in-order hit rate + bank-group units per 64 requests).
- Run size trades locality for spread: 64 B gives 16/16 units but 50% hits;
  1 KB behaves like RoBaRaCoCh. Kept 128–512 B.
- The first hash version XOR-ed the low hash bits into PC/SID. That barely helped
  MoE (4.0 -> 4.4 units), because adjacent experts differ only in low hash bits
  and a 1 KB slot already covers both PC and SID. Fixed by XOR-ing into
  **BG first**, then BA, SID, PC. MoE then gets 8 units.
- Layout alone gave per-head reads only 2 units (the 2 KB token stride skips
  the BG bits). Fixed by the in-set XOR (`KVC`): 8 units for KVX128.

**Ramulator check** (`configs/b1.yaml`, `analysis/plot_b1.py`): 9 traces
byte-identical to A0–A5 ones, seed 0; 9 mappers x 5 policies (Open, Closed,
CAP4, CAP8, CAP16) = 405 runs, 0 failed. Figures/tables
`results/b1/b1_best.png`, `b1_fixed.csv`, `b1_adaptive.csv`.

GB/s at each mapper's best policy (oracle baseline = best of RoBaRaCoCh /
MOP4CLXOR with any policy, chosen per trace):

| trace | oracle baseline | MOP4CLXOR+X | KVX128 (policy) | KVX256 | KVX128 / oracle |
|---|---|---|---|---|---|
| seq | 33.7 | 34.4 | 34.5 (CAP16) | 28.5 | 1.02 |
| rand | 21.4 | 13.8 | 21.5 (Closed) | 21.4 | 1.00 |
| kv whole | 34.0 | 35.1 | 34.3 (CAP16) | 28.6 | 1.01 |
| kv per-head | 25.2 | 25.0 | **35.2** (CAP8) | 26.5 | 1.40 |
| batch64 whole, 1 KB | 21.9 | 29.2 | 28.2 (CAP4) | 26.4 | 1.28 |
| batch64 whole, 256 B | 9.1 | 22.8 | **26.5** (CAP4) | 24.6 | **2.91** |
| MoE E64 T16 | 17.4 | 25.3 | 24.4 (CAP4) | **29.6** | 1.40 |
| mixed serial B16 | 17.6 | **32.3** | 30.7 (CAP4) | 26.4 | 1.74 |
| mixed overlap B16 | 17.3 | **32.5** | 30.8 (CAP4) | 26.5 | 1.78 |

Geometric-mean speedups (9 traces):

| configuration | vs oracle baseline | vs MOP4CLXOR+CAP4 | worst trace vs oracle |
|---|---|---|---|
| KVX128, policy per trace (adaptive bound) | **1.42** | **1.55** | **1.00** |
| KVX128, CAP4 or CAP16 per trace (two-mode) | 1.31 | 1.43 | |
| MOP4CLXOR+X, policy per trace | 1.31 | 1.43 | 0.64 (rand) |
| KVX128 + CAP4, fixed | 1.22 | 1.33 | 0.74 (rand) |
| MOP4CLXOR+X + CAP4, fixed | 1.22 | 1.33 | 0.56 (rand) |
| KVX256 + CAP8, fixed | 1.16 | 1.27 | 0.73 |

**Findings.**
1. *Fixing R1 recovers most of the lost bandwidth.* Multi-stream traffic goes
   1.3–2.9x faster (mixed step 17.6 -> 30.7–32.5 GB/s, i.e. 34% -> 60–63% of peak).
2. *The row hash on its own is prior art and does most of this.* MOP4CLXOR +
   the same hash ties KVX128 as a fixed configuration (1.33x vs 1.33x) and is
   slightly better on seq / mixed. The KV layout adds: per-head reads +40%,
   fine-interleaved batch +16% (best policy) / +55% (CAP4), random lines +56%,
   and **robustness**: with a per-trace policy KVX128 is never below the
   oracle baseline, while MOP4CLXOR+X drops to 0.64x on rand. Report it this way.
3. *The policy must adapt.* With a fixed CAP4, KVX128 loses 23–25% on single
   streams (seq, kv whole), because a single stream returns to the same bank
   row every 2 KB and CAP4 closes it too early. CAP16 fixes those (34.5 / 34.3)
   but loses the multi-stream gains. Choosing CAP4 or CAP16 per trace keeps 1.31x
   of the 1.42x bound. **Proposal (B) becomes a two-mode per-bank cap**: CAP4
   while banks see interleaved streams, CAP16 when a bank's next access returns
   to the same row.
4. For every candidate, the best fixed policy is the matched cap (cap = run / 32
   B: KVX128 -> CAP4, KVX256 -> CAP8, KVX512 -> CAP16), confirming R3.
5. KVX256 is best for MoE (29.6). The run size could be tuned per region later
   (weights vs KV), but one mapping is the cleaner proposal.

**Decision for B2.** Carry forward KVX128 (main), KVX256, and MOP4CLXOR+X as the
mandatory prior-art control, plus the baselines. Policies: Open, Closed, CAP4,
CAP8, CAP16, plus an **adaptive two-mode cap**. This one needs C++ (a new row
policy in `src/ramulator/controller/rowpolicy/impl/`), because a dynamic policy
cannot be emulated by rewriting traces. B2 runs on all A0–A5 traces with seeds
0–2.

**Caveats.** B1 used seed 0 only (Part A std was < 1%). The run sizes (128/256/512)
and the fold function are untuned. One channel only (the remap trick is
one-channel by construction).

## 2026-10-30 — B2 tooling: AdaptiveCAP row policy (C++)

**Where.** `~/ramulator2/src/ramulator/controller/rowpolicy/impl/adaptive_cap.cpp`
(new), one line in `src/ramulator/controller/CMakeLists.txt`, plus the Python
wrapper that the build's codegen step generates
(`python/ramulator/row_policy/adaptive_cap.py` and `__init__.py`). Nothing
else in Ramulator changed; the 13 pre-existing spec diffs were reported
"unchanged" by codegen. **The build runs codegen automatically**, which is
where those 13 uncommitted diffs came from. Backups of the pre-change `.so`
files and CMakeLists are in the session scratchpad.

**Design.** ClosedCAP with a per-bank cap on a doubling ladder
cap_lo … cap_hi (default 4/8/16). Each bank has a counter c in [0, 2L+1], with
level = c/2 (two votes per level change) and cap = cap_lo << level. Training
uses only *counterfactual* events, i.e. those where a neighbouring cap would
have acted differently:
- After a policy close, if the bank's next ACT reopens the same row, the close
  was premature: c + 1.
- After a policy close at the lowest level, if the next ACT is to another row:
  c − 1. After a higher-level close a different row is neutral.
- A conflict close by the scheduler after ≥ the next-lower cap's accesses:
  c − 1. Earlier conflict closes would have happened at any level and are ignored.

Closing mechanics (RD → RDA upgrade, PREpb fallback) are copied from ClosedCAP.
Counters are written to a JSON stats file and appear as `pol_*` columns in
results. Policy names: `Adaptive` (4/8/16), `Adaptive<lo>_<hi>`.

**How it got there (seed 0, KVX128, B1 traces).**
1. v1 (two caps 4/16, every early close and every "different row" counted
   against 16) got seq right (33.5 vs CAP16's 34.5) and every multi-stream trace
   right, but stuck kv_per_head at cap 4 (21.2 vs 35.2 at CAP8): 167k early
   closes with fewer than 4 accesses outvoted 250k premature closes, although
   those early closes say nothing about 4 vs 16.
2. v2 (counterfactual rule): 8 of 9 traces at the better of CAP4/CAP16. But
   per-head wants 8.
3. v3 (ladder 4/8/16): within 0–2% of the best fixed cap on 11 of 13
   trace×mapper pairs. It picks cap 16 for single streams, 8 for per-head, 4 for
   multi-stream, and 8 for KVX256's MoE. Misses: mixed serial 29.2 vs 30.7 (−5%;
   a few banks drift to 16 at phase changes) and rand 15.9 vs 21.5 (random
   64 B lines want cap 1–2, below the ladder).
4. Ladder 2/4/8/16 fixes rand (23.0, better than any fixed cap) but costs 1–5% on
   multi-stream traffic while it learns up from cap 2. Not tuned further, to avoid
   fitting the evaluation traces. Both ladders go into B2.

**Validation.**
- After the rebuild, 5 stored results (A0, A1, A3, two B1 candidate runs)
  re-ran **bit-identical**.
- `Adaptive4_4` == ClosedCAP4 and `Adaptive8_8` == ClosedCAP8, bit-identical,
  so only the cap choice differs from ClosedCAP.

**Sweep changes.** Trace generation and remapping now run in parallel before
simulation. `run_one` always emits the `pol_*` columns, and `sweep` keeps an
existing CSV's header (extra keys are dropped).

## 2026-10-30 — B2: head-to-head, and B3: ablation (same grid)

**Setup.** HBM3, 1 channel. 25 representative traces taken verbatim from the
A0–A5 configs (spot-checked byte-identical), covering every axis that
mattered: classic seq/rand, chunked C = 256 B / 4 KB, single-sequence KV
(block 8/16/32, whole and per-head), batched KV (B = 4/16/64, 1 KB and 256 B
interleave, whole and per-head), MoE (E8 T1/T16, E64 T4 Zipf/T16), and the
decode step (serial B = 1/16/64, ctx 8K, 256 B interleave, overlap). Seeds 0–2.
- Mappers: RoBaRaCoCh, MOP4CLXOR, MOP4CLXORX (prior-art control), KVX128
  (proposal), KVX256.
- Policies: Open, Closed, CAP4, CAP8, CAP16, Adaptive (4/8/16), Adaptive2_16.

25 x 3 x 5 x 7 = **2,625 runs, 0 failed**. Config `configs/b2.yaml`; analysis
`analysis/plot_b2.py`; outputs `results/b2/{b2_speedup.png, b3_ablation.png,
b2_per_trace.csv, b2_classes.csv}`.

References are computed from the data. The **best single baseline** is
MOP4CLXOR + CAP4 (best geomean of any Ramulator mapper x fixed policy). The
**oracle baseline** is, per trace, the best Ramulator mapper x fixed policy.

**B2: geomean speedup over the oracle baseline, by class.**

| configuration | classic | chunked | KV single | KV batched | MoE | decode step | **all** | all vs best single | worst trace vs oracle |
|---|---|---|---|---|---|---|---|---|---|
| best single baseline | 0.75 | 0.83 | 0.97 | 0.94 | 1.00 | 1.00 | 0.94 | 1.00 | 0.56 (rand) |
| MOP4CLXORX + CAP4 (prior art) | 0.76 | 0.83 | 0.96 | 1.37 | **1.45** | **2.00** | 1.29 | 1.37 | 0.56 (rand) |
| **KVX128 + Adaptive (proposal)** | 0.87 | **1.04** | **1.11** | **1.65** | 1.43 | 1.99 | **1.43** | **1.51** | 0.74 (rand) |
| KVX128 + Adaptive2_16 | **1.05** | 1.01 | 1.11 | 1.59 | 1.38 | 1.93 | 1.41 | 1.50 | **0.995** (c4K) |
| KVX256 + Adaptive | 0.79 | 0.90 | 0.87 | 1.47 | 1.31 | 1.74 | 1.24 | 1.32 | 0.74 |

Per trace (proposal vs oracle; seed std of the ratio ≤ 0.13 except one case):
seq 1.02, rand 0.74, c256 1.07, c4K 1.00; KV single 1.01–1.39 (per-head
b16: 25.2 -> 34.9 GB/s); KV batched 1.05–2.86 (B64 256 B: 9.4 -> 26.8); MoE
1.32–1.51; decode step 1.41–5.32 (B16 1K: 17.6 -> 30.1; B16 256 B: 5.6 -> 29.9
GB/s). Hit rate, averaged over traces: 64.8% -> 78.5% (best single baseline ->
proposal). Mean read latency (includes queueing) is 29% lower geomean, and 40%
lower on the decode step.

**B3: ablation, geomean over the best single baseline (all 25 traces).**

| step | config | all | notes |
|---|---|---|---|
| base | MOP4CLXOR + CAP4 | 1.00 | |
| policy only | MOP4CLXOR + Adaptive | 0.98 | the adaptive policy alone does not help (MOP4CLXOR's runs are already 4) |
| hash only (prior art) | MOP4CLXORX + CAP4 | 1.37 | most of the batched / MoE / decode-step gain |
| prior art + policy | MOP4CLXORX + Adaptive | 1.34 | the policy does not help the prior-art layout either |
| mapping only | KVX128 + CAP4 | 1.38 | best on KV batched (1.79) and decode step (2.04); KV single drops to 0.77 |
| **both** | **KVX128 + Adaptive** | **1.51** | the policy rescues KV single (0.77 -> 1.14) and chunked/classic; costs 2–3% on batched |

**Findings.**
1. *The proposal is 1.43x the per-trace oracle baseline and 1.51x the best single
   baseline* (geomean, 25 traces, 3 seeds), and 1.99x on the full decode step.
   The only trace below the oracle is rand (0.74), and that is still 1.32x the
   best single baseline.
2. *Adaptive2_16 meets B6* ("no regression on classic seq/rand"): worst trace
   0.995x of the oracle, at a cost of 1.43x -> 1.41x overall.
3. *The two halves need each other.* The policy alone (on MOP4CLXOR or on the
   prior-art layout) does not help. The mapping alone is 1.38x but loses 23% on
   single-sequence KV. Together: 1.51x.
4. *Against prior art the proposal wins by 10.6% overall* (1.43 vs 1.29 vs
   oracle): +15% KV single, +21% KV batched, +25% chunked, +15% classic, and up
   to +43% under fine interleaving (decode step 256 B: 29.9 vs 20.9 GB/s). It ties
   on the full decode step (1.99 vs 2.00) and is 1.4% behind on MoE. The R1 gain
   on the headline workload comes from the row hash, i.e. from prior art. Our
   contributions are the diagnosis (lock-step aliasing in LLM decode, including
   the dense GEMV) and robustness across the whole LLM access mix.
5. *Weakness found: the row-hash fold.* MoE E8 T1 varies with the seed (37.6 /
   37.6 / 21.7 GB/s). Experts 32 MB apart differ only in row bits 9–11, which the
   6-bit XOR-fold sends to BA/SID/PC and **never to the bank-group bits**. When
   the two active experts differ only in the PC bit (seed 2: experts 2 and 6),
   their bank groups still collide. MOP4CLXORX has the same flaw (24.3 on seed
   2). Fix for B4: make every row bit feed BG (e.g. BG ^= a 2-bit fold of the
   whole row, before the 6-bit fold), then re-run B2. This was deliberately
   *not* patched after seeing B2, to avoid tuning on the evaluation set.

**B4 / next.**
- The hash-fold fix above, evaluated on fresh seeds (3–5).
- Interleave jitter (CTAs drift out of lock step).
- Real (non-power-of-two) expert sizes.
- Multiple channels: needs a C++ mapper, since the remap trick is one-channel.
- B5: LPDDR5 / DDR5. The remap trick works per device if `dram_model` gets that
  device's geometry.
- B7 (optional): vLLM traces from the GB10.

## 2026-11-01 — B4a: reality check of lock-step aliasing (jitter, real expert sizes)

**Why.** Every multi-stream trace so far (batched KV, MoE, decode step) let
the streams take strict round-robin turns, and MoE experts were power-of-two
sized and aligned. That is exactly the setting that produces lock-step
aliasing (R1), and R1 carries most of B2's headline gain (via the row hash).
Real CTAs start at different times and run at different speeds, and real
expert tensors are not powers of two. Question: does R1, and our gain,
survive?

**Tooling.** `traces/gen_trace.py` got three new options:
- `--skew-bytes S`: each stream starts after a random delay of up to S bytes
  of its own reads.
- `--drift d`: each stream runs at a random speed in [1 − d, 1 + d]; turns
  are merged by start time.
- `--expert-bytes`: MoE expert size (non-power-of-two allowed).

Jitter uses its own RNG (`default_rng([seed, 1])`), so a jittered trace reads
the same blocks / experts as the unjittered one with the same seed; only the
order changes. With both at 0, traces are byte-identical to the B2 ones.

**Setup.** The 8 multi-stream B2 traces (a3_B16_whole, a3_B64_whole_i256,
a3_B16_per_head_i256, a4 E8 T1, a4 E64 T16, a5 serial / overlap B16 ctx1K,
a5 serial B16 i256), each at 5 levels: none, skew 4K, skew 64K (one full
bank row-set, offsets fully decorrelated), drift 2%, drift 10%. Plus real
expert sizes: 21 MiB (Mixtral-like, scaled 1/16) for E8 and 3 MiB
(OLMoE-like, scaled 1/4) for E64, without jitter and at 2% drift. 44 traces x
3 seeds x 4 mappers (RoBaRaCoCh, MOP4CLXOR, MOP4CLXORX, KVX128) x 7 policies
= **3,696 runs, 0 failed** (cumulative 8,643). Config `configs/b4a.yaml`;
analysis `analysis/plot_b4a.py`; outputs `results/b4a/{b4a_levels.png,
b4a_jitter.png, b4a_levels.csv, b4a_per_trace.csv}`. References as in B2:
oracle = best Ramulator mapper x fixed policy per trace; best single =
MOP4CLXOR + CAP4.

**Geomean over the 8 base traces, per level** (`b4a_levels.csv`):

| level | oracle GB/s | oracle vs none | best single vs oracle | prior art (MOP4CLXORX+CAP4) vs oracle | **proposal (KVX128+Adaptive) vs oracle** | KVX128+Adaptive2_16 | proposal vs prior art |
|---|---|---|---|---|---|---|---|
| none | 14.1 | 1.00 | 0.97 | 1.77 | **2.02** | 1.95 | 1.14 |
| skew 4K | 24.7 | 1.75 | 0.91 | 0.98 | **1.13** | 1.09 | 1.15 |
| skew 64K | 27.7 | 1.96 | 0.89 | 0.88 | 0.97 | 0.94 | 1.11 |
| drift 2% | 24.5 | 1.74 | 0.91 | 0.99 | **1.13** | 1.09 | 1.14 |
| drift 10% | 26.4 | 1.87 | 0.90 | 0.92 | 1.03 | 0.99 | 1.13 |

(Prior art + Adaptive is identical to prior art + CAP4 to 3 digits at every level.)

**Per-trace highlights** (`b4a_per_trace.csv`, GB/s, seed means):
- *Fine-granule traffic* (per-head KV, 256 B interleave): the proposal sits
  at 26.0–26.9 GB/s at every level, with 74% hits vs 47–52% for the best
  baseline. Under jitter it is 1.06–1.25x the oracle on the two a3 traces and
  1.09–1.61x on a5 serial i256 (2% drift: 26.5 vs 16.4); 1.4–1.6x prior art,
  which stays at ~17–18 GB/s.
- *Coarse traffic* (1 KB interleave: a3_B16_whole, E64 T16, a5 serial /
  overlap): at mild jitter (skew 4K, drift 2%) the proposal is 0.98–1.12x the
  oracle; at heavy jitter (skew 64K, drift 10%) it is 0.92–0.99x, i.e. 1–8%
  below MOP4CLXOR + CAP4, which is the oracle on all of these. Prior art is
  3–9% above the proposal on every jittered coarse trace. The loss has two
  parts: KVX128 + CAP4 (its best fixed policy here) is 0.94–1.01x the oracle
  at heavy jitter (mapping), and Adaptive is 0–5% below KVX128 + CAP4 (policy;
  worst a5 serial drift 10%: 26.8 vs 28.3 GB/s).
- *MoE E8 T1* (2 experts): proposal 32.3 / 32.0 GB/s at none / skew 4K, but
  26.3 at skew 64K (0.81x oracle) and 29.0–29.1 at drift (0.92x). Partly the
  known row-fold flaw (B2 finding 5), which jitter now exposes on more seeds.
- *Real expert sizes*: the baselines do not care (oracle 24.48 / 17.43 GB/s,
  identical to the power-of-two traces; lock-step aliasing is the same). The
  row-hash gain in lock step shrinks: E8 21 MiB prior art 28.0 / proposal 26.9
  (vs 31.0 / 32.3 at power-of-two); E64 3 MiB 22.1 / 21.4 (vs 25.4 / 24.5).
  At 2% drift they match the power-of-two drift results.

**Findings.**
1. *Lock-step aliasing is fragile.* 2% drift or 4 KB of start skew raises the
   oracle baseline from 14.1 to ~24.5 GB/s (1.74x). Part A's −36% to −72%
   batching losses need streams that stay in near-perfect step.
2. *The row hash (prior art, and inside KVX128) stops helping under jitter*
   and costs a little: 0.88–0.99x the oracle. The B2 "1.99x on the decode
   step" holds only in the lock-step world.
3. *The 128 B layout (R2) + adaptive cap (R3) survives.* On fine-granule
   traffic the proposal's gain does not depend on timing, and the
   proposal-vs-prior-art ratio stays at 1.11–1.15x geomean at every level.
4. *Weak spot: coarse traffic with heavy jitter* (1–8% below MOP4CLXOR + CAP4)
   and 2-expert MoE at 64K skew (−19%). Mostly the mapping, plus up to 5% from
   the adaptive policy not quite matching a fixed cap of 4.
5. *Real expert sizes do not change the baselines;* they somewhat reduce what
   the row hash recovers in lock step.

**Consequences for the plan.**
- From now on report every comparison in two worlds: perfect lock step and
  2% drift. A design is good only if it does not lose in either.
- Measuring how in-step real concurrent streams are (B7, GB10) moves up: it
  decides how much of the story R1 can carry.
- B4b: fix the row fold (every row bit must reach BG) for KVX128 and
  MOP4CLXORX alike, and test KVC128 (layout without row hash); fresh seeds 3–5.
- B4c: region-aware mapping (128 B runs for KV, long runs for weights) to
  close the coarse-traffic gap.

## 2026-11-06 — B4b: row-hash fix (v2) and the no-hash layout, both worlds, fresh seeds

**Setup.** Pre-registered in the B2 entry (finding 5) and README Step 3.
- *Row hash v2* (`dram_model.row_hash(full_bg=True)`): BG gets a 2-bit fold of
  the whole row, so every row bit can move the bank group; BA/SID/PC keep the
  v1 bits. (XOR-ing both folds into BG would cancel row bits 0,6,12 / 1,7,13.)
  New mappers `KVX128F` (proposal) and `MOP4CLXORXF` (prior-art control).
- *KVC128*: the same 128 B layout with no row hash (B4a suggested the hash
  stops paying under drift).
- Checks before running: all hashed mappers are bijections over the channel
  (`dram_model.check_bijection`, exhaustive over 2^28 addresses); the
  refactored v1 mappers write remapped traces byte-identical to the stored B2
  ones. On the B2 failure trace (MoE E8 T1, seed 2) v2 raises the in-order
  model's bank-group units per 64-request window from 8 to 16 (v1: 8, same as
  no hash) — a mechanism check, not an evaluation.
- Grid: the 25 B2 traces in lock step + the 16 multi-stream ones (a3/a4/a5) at
  2% drift; seeds **3–5** (fresh); mappers RoBaRaCoCh, MOP4CLXOR, MOP4CLXORX,
  MOP4CLXORXF, KVX128, KVX128F, KVC128; the 7 B2 policies. **6,027 runs, 0
  failed** (cumulative 14,670). Config `configs/b4b.yaml`; analysis
  `analysis/plot_b4b.py`; outputs `results/b4b/{b4b_worlds.csv,
  b4b_per_trace.csv, b4b_worlds.png, b4b_fix.png}`. The sweep was restarted
  once at 610 runs to move it to a detached systemd unit (restartable; CSV
  checked intact).

**Geomean vs the per-trace oracle baseline** (`b4b_worlds.csv`; "lock step"
= 25 traces, "MS" = the 16 multi-stream ones, "drift" = those 16 at 2%):

| config | lock step (25) | lock step MS (16) | drift 2% (16) | worst seed, lock step MS |
|---|---|---|---|---|
| best single (MOP4CLXOR+CAP4) | 0.942 | 0.976 | 0.943 | 0.81 |
| prior art v1 (MOP4CLXORX+CAP4) | 1.295 | 1.608 | 1.011 | 1.015 |
| prior art v2 (MOP4CLXORXF+CAP4) | 1.279 | 1.582 | 1.009 | 1.004 |
| **proposal v1 (KVX128+Adaptive)** | **1.432** | **1.722** | 1.076 | 0.975 |
| proposal v2 (KVX128F+Adaptive) | 1.422 | 1.703 | **1.077** | 0.968 |
| KVX128F+Adaptive2_16 | 1.409 | 1.644 | 1.041 | 0.955 |
| KVX128F+CAP4 (mapping only) | 1.294 | 1.705 | 1.090 | 1.096 |
| no hash (KVC128+Adaptive) | 0.985 | 0.963 | 0.914 | 0.746 |

By class, drift world (proposal v2 / prior art v2 / KVC128): KV batched
1.078 / 0.891 / 0.995; MoE 0.949 / 1.011 / 0.899; decode step 1.170 / 1.142 /
0.850.

**Findings.**
1. *B2 reproduces on fresh seeds.* Proposal v1 is 1.432x the oracle and 1.52x
   the best single baseline (B2: 1.43x / 1.51x); prior art 1.295x (B2: 1.29x).
2. *The row-hash fix does not pay off on the evaluation seeds.* v2 is neutral
   to slightly worse: lock step 1.422 vs 1.432 (proposal), 1.279 vs 1.295
   (prior art); drift world identical (1.077 vs 1.076). The v1 flaw did not
   recur on seeds 3–5 (MoE E8 T1 seed spread 0.995 under v1), so there was
   nothing for v2 to fix here, and v2 does not improve the worst seed (0.968
   vs 0.975). One clear regression: a5_serial_B16_ctx1K_i256 in lock step,
   proposal 30.96 -> 27.34 GB/s (−12%) and prior art 21.59 -> 18.98 (−12%);
   not present at 2% drift (26.77 vs 26.65). Cause not yet investigated.
3. *The row hash is needed by the 128 B layout in both worlds.* Without it
   (KVC128) the layout falls below the oracle: 0.963x in lock step MS and
   0.914x at 2% drift (vs 1.077x with the hash). B4a's "hash stops helping
   under drift" holds for the baseline layout (prior art ~1.01x oracle at
   drift), not for ours: the 128 B runs spread a stream over 16 bank-group
   units and the hash is what keeps concurrent streams from sharing them.
   KVC128 is dropped.
4. *Two worlds, per the rule from B4a.* The proposal does not lose overall in
   either world (1.70–1.72x / 1.08x of the oracle on multi-stream traffic), and
   beats prior art in both (1.07x at drift). It still loses on MoE at drift
   (0.949x; E8 T16 0.91x, E8 T1 0.91x) and on a3_B4_whole at drift (0.88x).
5. *Policy at drift.* KVX128F + fixed CAP4 (1.090x) edges AdaptiveCAP (1.077x)
   on multi-stream traffic at drift, consistent with B4a's up-to-5% policy cost
   on coarse traffic; AdaptiveCAP is still needed for single-stream KV (KV
   single: CAP4 0.749x vs Adaptive 1.104x).

**Open decision.** v2 was pre-registered as the fix; on fresh seeds it is not
better and regresses one trace. Options: keep v1 as the reported design (flaw
documented as a rare failure); or design a v3 and judge it on new seeds 6–8
(seeds 3–5 are now spent for this question). Before either, quantify offline
how often v1's BG blind spot is hit for random expert / block placements.

## 2026-11-06 — B7a: lock-step aliasing on real hardware (GB10 microbenchmark)

**Why.** B4a showed R1 (lock-step aliasing) only exists if concurrent streams
stay in near-perfect step. Two questions for real hardware: (1) are aligned
concurrent streams slower than decorrelated ones, and (2) how in-step do
concurrent CTAs actually run, in the units of our trace knobs?

**Setup.** `bench/aliasing.cu` (run via `bench/run_b7a.sh`, analysis
`analysis/plot_b7a.py`; outputs `results/b7a/{results_20261106_192333.csv,
b7a_summary.csv, b7a_bandwidth.png, b7a_timing.png}`). NVIDIA GB10 (48 SMs,
24 MB L2, LPDDR5X), driver 580.178.04, CUDA 13.0, machine idle (no sweep).
N CTAs of 128 threads, each reading its own buffer of L bytes start to end in
steps of 2 KB (unroll 1) or 8 KB (unroll 4) with streaming loads; L2 flushed
before each launch; N = 48–576 (all resident), L = 256 KB / 1 MB / 4 MB
(combos reading < 64 MB skipped); 7 reps, the four modes interleaved per rep.
- aligned: base_i = i x P (P = 2 x next_pow2(L)); shifted: + random multiple of
  256 B; rotated: aligned bases, random start step (wraps); gridstride:
  contiguous reference.
- %globaltimer per CTA at 32 checkpoints (resolution measured: 32 ns, ~80 B of
  per-CTA progress) -> start skew (bytes), speed spread d (as in `--drift d`),
  and the p10–p90 spread of CTA progress (bytes).

**Results** (`b7a_summary.csv`, medians over reps; rep-to-rep range mostly
< 2%).
- Bandwidth 140–242 GB/s (the 48-CTA, 2 KB-step case is latency-bound at
  143); ≥ 192 CTAs saturate at ~240 GB/s.
- **aligned / rotated = 0.986–1.008 in all 22 configs**: putting the same
  streams out of step changes nothing. aligned / shifted = 0.997–1.077:
  aligned is never slower; shifted is up to 8% slower at 2 KB steps (its
  256 B-granular bases split each step over more DRAM pages / bursts).
  aligned / gridstride = 0.96–1.005.
- **No measurable lock-step aliasing penalty on the GB10**, including the
  256 KB buffers (pitch 512 KB, so bases are genuinely aligned inside one
  2 MB physical page).
- How in-step CTAs run (aligned mode, configs where all CTAs ran
  concurrently): start skew p50 40–160 B (1–2 timer ticks: CTAs start
  together); speed spread **d = 0.003–0.044 (median ~0.016)**; progress spread
  p10–p90 **17–182 KB** (grows with buffer length: 17–65 KB at 256 KB–1 MB,
  60–180 KB at 4 MB).
- Excluded: 576 CTAs at unroll 1 (d ≈ 1.3–1.5, start skew p90 up to 6.7 MB):
  some CTAs only started after others finished, i.e. not all 576 were
  concurrently scheduled even though occupancy allows it. Bandwidth rows are
  still valid; timing rows are not.

**Interpretation.**
1. Real CTAs start together but drift: ~1–4% speed spread and tens of KB of
   progress spread, i.e. between the B4a "drift 2%" and "skew 64K" levels.
   Strict lock step (the Part A / B2 world) does not describe this GPU; the
   2%-drift world is the realistic one to lead with.
2. The absence of a penalty has two possible causes we cannot separate here:
   the natural drift above, and the GB10 memory controller's own address
   hash (rotated = aligned suggests the hardware is insensitive to stream
   alignment either way). Both point the same way for the paper: R1 is a
   modelling artefact of strict round-robin traces, or is already handled by
   hardware hashing; R2 + R3 (granule layout + adaptive cap) must carry the
   contribution.
3. Caveats: LPDDR5X, not HBM3; ≥ 2 MB pitches are only aligned mod 2 MB
   physically; steps were 2–8 KB, not the 256 B per-head granule; one GPU.

## 2026-11-06 — B4b2: new row hashes (v3, v4), judged on held-out seeds 6–8

**Why.** B4b: the pre-registered fix v2 did not help. Diagnosis (offline, no
simulation): v1 and v2 give row bits i and i+6 the *same* 6-bit pattern, so
streams whose rows differ in such a pair land in the same bank (10 of 91 row-bit
pairs); v2 only made single bits move BG, and raised the pairs that leave BG
unchanged from 34 to 42.

**New hashes** (`sim/dram_model.py`, `_hash_columns`). A distinct odd-weight
6-bit pattern per row bit (over bg0 bg1 ba0 ba1 sid pc), so no 1-, 2- or 3-bit
row difference cancels (0 same-bank pairs / triples):
- **v3** (`KVX128H`, `MOP4CLXORXH`): BG part cycles 01 -> 10 -> 11 (every row bit
  moves BG; 26 of 91 pairs leave BG unchanged). Rule fixed before any run.
- **v4** (`KVX128J`, `MOP4CLXORXJ`): every pattern sets bg1, the BG bit a
  256 B / 1 KB stream turn does not span. Added after an offline in-order-model
  check on dev seeds 0–5 (v3 left MoE E8 T16 seeds 3/4 at 8 of 16 BG units per
  window; v4 16), before any v3/v4 Ramulator run.
- Checks: all bijective (exhaustive); refactored v1/v2 reproduce the stored
  B4b remaps byte for byte.

**Setup.** Same 41 traces as B4b (25 lock step + 16 multi-stream at 2% drift),
**seeds 6–8** (held out). Baselines x 5 fixed policies (oracle);
MOP4CLXORX{,F,H,J} and KVX128{,F,H,J} x {CAP4, Adaptive, Adaptive2_16}.
**4,182 runs, 0 failed** (cumulative 18,852). Configs `configs/b4b2.yaml` +
`configs/b4b2_cand.yaml` (one exp); analysis `analysis/plot_b4b2.py`; outputs
`results/b4b2/{b4b2_worlds.csv, b4b2_per_trace.csv, b4b2_worlds.png,
b4b2_versions.png}`.

**Proposal (KVX128<v> + Adaptive), geomean vs oracle** (`b4b2_worlds.csv`):

| hash | lock step (25) | lock step MS (16) | drift 2% (16) | worst seed, lock step MS | MoE lock step | decode step lock step |
|---|---|---|---|---|---|---|
| v1 | 1.419 | 1.698 | 1.073 | 0.877 (E8 T1 s7) | 1.348 | 2.026 |
| v2 | 1.407 | 1.674 | 1.072 | 0.843 (E8 T1 s7) | 1.354 | 1.963 |
| **v3** | **1.422** | 1.701 | **1.074** | **1.002** | 1.519 | 1.904 |
| v4 | 1.418 | **1.707** | 1.070 | 0.874 (E8 T1 s8) | **1.577** | 1.884 |

Prior art (MOP4CLXORX<v> + CAP4), lock step / drift: v1 1.285 / 1.010, v2 1.277
/ 1.009, v3 1.288 / 1.012, v4 1.288 / 1.010. Proposal vs prior art with the
same hash: 1.10x lock step, 1.06x drift, for every version.

**Findings.**
1. *v1's failure recurs on held-out seeds.* MoE E8 T1, seed 7: v1 seed spread
   0.574 (min/max over seeds), v2 0.552, v4 0.576; **v3 0.978**. It is not rare:
   it hit one of three seeds in both B2 and B4b2.
2. *v3 matches v1 on average in both worlds* (1.422 vs 1.419; 1.074 vs 1.073)
   and removes the worst case (worst seed 1.002 vs 0.877). It shifts gains
   between classes: MoE +12.7% (1.348 -> 1.519), decode step −6.0% (2.026 ->
   1.904; a5_serial_B16_ctx1K −10.6%, a5 i256 −9.9%).
3. *v4 did not hold up* on fresh seeds: best MoE (1.577) but the E8 T1 failure
   is back (0.576) and it costs on per-head KV (a2_b32 per-head 37.1 -> 32.5).
   The dev-set-motivated tweak was overfitted; v3's a-priori rule was better.
4. *At 2% drift all four are equivalent* (1.070–1.074): the hash version only
   matters in lock step.

**Decision.** Keep v1 as the reported proposal (user's choice) and carry v3
along as the robust alternative in B4c / B4d, reporting both. v2 and v4 are
dropped.

## 2026-11-06 — B4c: region-aware mapping, held-out seeds 9–11

**Design** (fixed before the run; weight layout chosen on dev seeds 0–5).
`RA128<s>` (`sim/dram_model.py`): the serving engine declares weight regions
(attention weights, MoE experts; from the trace meta,
`dram_model.regions_from_meta`) and a few range registers pick the mapping per
region: weight regions -> `MOP4CLXORX<s>` (prior-art layout, best known for MoE
in both worlds), KV cache / undeclared memory -> `KVX128<s>`. Every mapper here
keeps the row and only permutes inside a 64 KB row-set, so mixing them per
aligned region is a bijection (checked exhaustively). In the decode-step traces
80% of requests fall in weight regions. Row hashes v1 and v3.

**Setup.** Same 41 traces, seeds 9–11. Baselines x 5 fixed policies; prior art
MOP4CLXORX{,H} and proposal KVX128{,H} x {CAP4, Adaptive, Adaptive2_16};
RA128{,H} x the same three policies, simulated only on the 20 traces with
weight regions (a4, a5) — on the others it maps every address exactly as
KVX128<s> and the analysis reuses those runs. **3,066 runs, 0 failed**
(cumulative 21,918). Configs `configs/b4c{,_cand,_ra}.yaml`; analysis
`analysis/plot_b4c.py`; outputs `results/b4c/{b4c_worlds.csv,
b4c_per_trace.csv, b4c_worlds.png}`.

**Geomean vs oracle** (`b4c_worlds.csv`):

| config | lock step (25) | lock step MS (16) | drift 2% (16) | MoE lock / drift | decode step lock / drift |
|---|---|---|---|---|---|
| prior art v1 (CAP4) | 1.278 | 1.577 | 1.010 | 1.376 / 1.015 | 2.016 / 1.144 |
| proposal v1 (Adaptive) | **1.397** | 1.658 | 1.072 | 1.298 / 0.949 | 1.992 / **1.162** |
| region-aware v1 + Adaptive | 1.385 | 1.636 | 1.052 | 1.376 / 1.014 | 1.848 / 1.057 |
| region-aware v1 + CAP4 | 1.292 | 1.700 | 1.089 | 1.376 / 1.015 | **2.004** / 1.138 |
| proposal v3 (Adaptive) | **1.415** | 1.689 | 1.075 | 1.498 / 0.963 | 1.913 / 1.156 |
| region-aware v3 + Adaptive | 1.394 | 1.648 | 1.052 | 1.548 / 1.024 | 1.754 / 1.049 |
| region-aware v3 + CAP4 | 1.296 | **1.712** | **1.090** | **1.549 / 1.024** | 1.894 / 1.132 |

**Findings.**
1. *Region-aware mapping fixes MoE as intended*: drift 0.949 -> 1.014 (v1),
   0.963 -> 1.024 (v3), i.e. prior-art level, and lock step 1.298 -> 1.376 (v1).
2. *With the adaptive policy it loses overall*, in both worlds (1.385 vs 1.397
   lock step; 1.052 vs 1.072 drift), because the decode step collapses on some
   traces below *both* of its parts: a5_serial_B1_ctx1K 20.2 GB/s vs 27.4
   (proposal) and 31.0 (prior art); a5 i256 22.0 vs 30.2. The KV and weight
   regions share banks; the single-stream KV traffic trains the per-bank
   AdaptiveCAP to long caps, which the weight layout (4 accesses per bank-row
   visit) then pays for with conflicts.
3. *With a fixed CAP4, region-aware mapping is the best design on multi-stream
   traffic in both worlds* (lock step MS 1.700 / 1.712, drift 1.089 / 1.090,
   vs proposal 1.658 / 1.072), but CAP4 loses single-stream KV (0.749) and
   classic traffic, so lock step overall drops to 1.292.
4. Hence the missing piece is a *region-aware policy*: fixed cap 4 for rows in
   weight regions (no training from them), adaptive for the rest. That is the
   optional half of Step 4; built as B4e (seeds 15–17, plus 16 channels on
   seeds 12–14). The diagnosis comes from seeds 9–11, so it is judged on others.

## 2026-11-06 — B4d: 16 HBM3 channels, held-out seeds 12–14

**Setup.** One HBM3 stack = 16 channels (peak 819 GB/s), same 41 traces, seeds
12–14. Ramulator's `CacheLineInterleave` is a pure bit slice, so candidate
mappings stay exact with remapped traces (`dram_model._decode_units` /
`encode_mc`; all eight 16-channel mappers checked bijective exhaustively over
2^32 units). The trace frontend now ticks 16x per memory cycle (at 1:1 it
capped the system at ~102 GB/s). Baselines: RoBaRaCoCh / MOP4CLXOR with the
default 32 B channel interleave and with 256 B interleave (`.I256`) x 5 fixed
policies (oracle = best per trace). Candidates x {CAP4, Adaptive,
Adaptive2_16}: per-channel prior art / proposal (`MOP4CLXORX`, `KVX128` behind
the 32 B channel interleave) and channel-aware variants (`...M`: for KVX the
channel bits sit right above the 128 B run, plus a row hash XOR-ed into the
channel bits; RA128 multi-channel). **5,412 runs, 0 failed** (cumulative
27,330). Configs `configs/b4d{,_cand}.yaml`; analysis `analysis/plot_b4d.py`;
outputs `results/b4d/{b4d_worlds.csv, b4d_per_trace.csv, b4d_worlds.png}`.

**Geomean vs oracle** (`b4d_worlds.csv`; MoE / decode step = class columns):

| config | lock step (25) | lock step MS (16) | drift 2% (16) | drift GB/s | MoE lock / drift | decode lock / drift |
|---|---|---|---|---|---|---|
| best single baseline (MOP4CLXOR CAP4) | 0.868 | 0.888 | 0.839 | 211 | 1.00 / 0.91 | 0.94 / 0.96 |
| prior art v1, channel-aware | 1.104 | 1.294 | 0.942 | 237 | 3.92 / 1.36 | 1.02 / 1.01 |
| prior art per-channel (v1) | 1.112 | 1.308 | 0.953 | 240 | 4.00 / 1.38 | 1.02 / 1.02 |
| proposal v1, channel-aware | 1.146 | 1.360 | 1.120 | 282 | 4.06 / 1.45 | 1.00 / 1.26 |
| proposal v3, channel-aware | 1.184 | 1.403 | 1.156 | 291 | 4.54 / 1.62 | 1.01 / 1.28 |
| region-aware v3 + Adaptive | 1.182 | 1.400 | 1.028 | 259 | 5.01 / 1.43 | 0.94 / 1.01 |
| region-aware v3 + CAP4 | 1.161 | 1.412 | 1.042 | 262 | 5.01 / 1.43 | 0.96 / 1.05 |
| **proposal per-channel (v1, Adaptive)** | **1.462** | **1.926** | **1.226** | **309** | **6.08 / 1.66** | **1.60 / 1.44** |

**Findings.**
1. *The proposal holds at 16 channels on held-out seeds.* Every proposal
   variant beats the oracle baseline and the matching prior art in both worlds.
   Channel-aware proposal v1 vs prior art v1: +3.8% lock step, +18.9% drift.
2. *The channel-aware layout (`M`) was the wrong choice.* Keeping Ramulator's
   32 B channel interleave and applying KVX128 per channel wins clearly:
   1.462 vs 1.146 (lock step) and 1.226 vs 1.120 (drift). That is +32% / +30%
   over per-channel prior art. The `M` variants get *higher* row hit rates
   (e.g. a3_B64_whole_dr02: 0.741 vs 0.579) but lower bandwidth. Placing a
   128 B run in one channel concentrates bursts on a few controllers, while the
   32 B interleave spreads consecutive requests over all 16. Caveat: the trace
   frontend is a single in-order stream that blocks when the target
   controller's queue is full, which rewards spreading. A GPU with many
   independent SMs would feel less of this, so part of the gap may be a
   frontend artefact. Prior art shows the same direction, much weaker
   (1.112 vs 1.104).
3. *MoE at 16 channels is pathological for the baselines*: 28.8 GB/s on
   a4_e64k8_t16_uniform (lock step). The expert rows alias onto the same
   banks in every channel. Any row hash fixes it (4–6x), which dominates the
   MoE-class geomeans. Drift still leaves the hashes 1.36–1.66x ahead.
4. *Region-aware mapping no longer helps at 16 channels.* In drift its MoE
   gain over the proposal is gone (1.43 vs 1.62 for v3) and it loses on the
   decode step (1.01 vs 1.28). Weight-region rows use the 32 B-channel prior
   art layout while KV uses the run layout, so the two parts load channels
   differently. The per-channel region-aware variant (same channel slice for
   both parts) is queued as addendum 3.
5. *Seed spread is real but shared.* The worst per-seed ratio is ~0.43–0.55 for
   every mapper, on per-head KV traces where RoBaRaCoCh + CAP8 is the oracle
   (a3_B16_per_head_i256: oracle 179 GB/s, all candidates 98–127). Per seed,
   the proposal's lead over the matching prior art holds on all three
   (per-channel +27–33%, channel-aware +3–20%, lock step and drift). Every candidate stays below the oracle
   on single-stream KV and classic traffic (KV single 0.75–0.94).
6. v3 again ≥ v1 (lock step +3.3%, drift +3.2%), with no seed regressions.

**Follow-ups queued** (`sim/queue_final.sh`, unit `amcas-final`, after B5; this
entry was written by a second Claude session on the same conversation, which
had queued an equivalent addendum as `amcas-queue3`; that was stopped at 23:49
before producing results, to avoid running alongside B5 and writing duplicates):
- addendum `configs/b4d_v3.yaml` (per-channel KVX128H / MOP4CLXORXH x
  {Adaptive, CAP4}) and `configs/b4d_rp.yaml` (per-channel RA128{,H} x
  {RAdaptive, Adaptive, CAP4} and KVX128{,H} x RAdaptive, weight traces),
  same seeds 12–14; `plot_b4d.py` picks them up.
- **B4f**: because the per-channel layout was chosen *after* seeing B4d, it is
  confirmed on fresh seeds 18–20 (16 channels: baselines, prior art v1/v3,
  proposal v1/v3, region-aware v1/v3 + RAdaptive). B4f, not B4d, gives the
  final 16-channel numbers.

## 2026-11-07 — B5: LPDDR5 and DDR5 (is the idea HBM-specific?), seeds 12–14

**Setup.** One channel each, same 41 traces (25 lock step + 16 at 2% drift),
seeds 12–14. LPDDR5 = LPDDR5_16Gb_x16 @ 6400 (LPDDR5 controller; 16 banks in
4 BGs, 2 KB rows, 32 B requests, peak 12.8 GB/s; the GB10's memory family).
DDR5 = DDR5_16Gb_x8 @ 4800AN, one 32-bit sub-channel (GenericDDR; 32 banks in
8 BGs, 4 KB rows, 64 B requests, peak 19.2 GB/s). All-bank refresh. Mappers
re-expressed over each geometry in `sim/dram_geom.py` (self-test: identical to
`dram_model` on HBM3; all mappers bijective), simulated via remapped traces
(checked bit-identical against native Ramulator MOP4CLXOR on both; this
exposed a Ramulator quirk the model now reproduces: MOP4CLXOR XORs leftover
column bits into the row on these geometries). The v3 / v4 row-hash rules are
re-derived per geometry; with 4–5 bank-side bits for 16 row bits the patterns
must repeat, so some row-bit pairs cancel whatever the rule. Baselines x 5
fixed policies; prior art MOP4CLXORX + CAP4; proposal KVX128{,H} x {Adaptive,
CAP4}; region-aware RA128{,H} + Adaptive (weight traces). **4,176 runs, 0
failed** (cumulative 31,506). Configs `configs/b5{,_cand,_ra}.yaml`; analysis
`analysis/plot_b5.py`; outputs `results/b5/{b5_worlds.csv, b5_per_trace.csv,
b5_worlds.png}`.

**Geomean vs oracle** (`b5_worlds.csv`; % of peak = geomean bandwidth):

| DRAM | config | lock step (25) | lock step MS (16) | drift 2% (16) | vs prior art lock / drift | % of peak lock / drift |
|---|---|---|---|---|---|---|
| LPDDR5 | oracle baseline | 1.000 | 1.000 | 1.000 | 1.02 / 1.06 | 74 / 78 |
| LPDDR5 | prior art v1 | 0.978 | 1.098 | 0.947 | 1.00 / 1.00 | 72 / 74 |
| LPDDR5 | **proposal v1** | **1.108** | **1.213** | **1.031** | **1.133 / 1.089** | **82 / 81** |
| LPDDR5 | proposal v3 | 1.096 | 1.195 | 1.030 | 1.121 / 1.088 | 81 / 81 |
| LPDDR5 | proposal v1, CAP4 | 1.028 | 1.153 | 0.974 | 1.051 / 1.028 | 76 / 76 |
| LPDDR5 | region-aware v1 + Adaptive | 1.080 | 1.166 | 1.006 | 1.104 / 1.062 | 80 / 79 |
| DDR5 | oracle baseline | 1.000 | 1.000 | 1.000 | 0.90 / 0.97 | 81 / 88 |
| DDR5 | prior art v1 | 1.114 | 1.183 | 1.031 | 1.00 / 1.00 | 90 / 91 |
| DDR5 | **proposal v1** | **1.122** | **1.196** | **1.035** | 1.007 / 1.004 | 91 / 91 |
| DDR5 | proposal v3 | 1.124 | 1.199 | 1.036 | 1.009 / 1.004 | 91 / 91 |

**Findings.**
1. *LPDDR5: the idea carries over.* Proposal v1 is 1.11x the oracle in lock
   step and 1.03x at 2% drift (prior art 0.98 / 0.95), i.e. 1.13x / 1.09x
   prior art, never below the oracle on the drift world's classes (KV batched
   1.03, MoE 1.01, decode step 1.05). Worst seed ratio: proposal 0.85 (lock
   step) / 0.96 (drift), vs prior art 0.52 / 0.72 and best single 0.52 / 0.71.
2. *The adaptive policy matters more on LPDDR5*: the same mapping with CAP4 is
   1.03 / 0.97 (vs 1.11 / 1.03 with AdaptiveCAP) — fewer banks (16), so a
   mismatched cap costs more.
3. *DDR5: no headroom, no harm.* The baselines already reach 81–88% of peak
   (likely because one 32-bit sub-channel at 19.2 GB/s has 32 banks to
   spread over; not investigated); every hashed design reaches ~91%. Proposal = prior art (1.007 / 1.004),
   both 1.12x / 1.03x the oracle. The R1 gain (row hash) is what remains;
   R2/R3 have little to fix when the controller is not the bottleneck.
4. *Region-aware mapping with plain AdaptiveCAP again costs* (LPDDR5 1.080
   vs 1.108 lock step, 1.006 vs 1.031 drift), as on HBM3 (B4c). The
   region-aware policy (B4e) was not part of B5.
5. v3 vs v1: equal within 1% on both (the hash rules degenerate on 4–5
   bank-side bits).

**Takeaway.** The proposal is not HBM-specific: it helps where the memory is
the bottleneck and bank-level parallelism is scarce relative to request rate
(HBM3, LPDDR5), and is neutral where the baseline is already near peak (one
DDR5 sub-channel).

## 2026-11-07 — B4e: region-aware row policy, held-out seeds 15–17

**Design** (from the B4c diagnosis on seeds 9–11; fixed before this run).
`RAdaptive` = AdaptiveCAP with two new parameters (`weight_rows`,
`weight_cap`; C++ in `~/ramulator2-rp`, a separate build so the running sweeps
were not disturbed): a row in a declared weight region closes after 4
accesses, and neither its closes nor the ACTs that open it train or judge the
bank's counter. `run_one.py` passes the trace's weight regions as row ranges
(every AMCAS mapping keeps row = row-set index). Checks: the copy build is
bit-identical to `~/ramulator2` on stored B4c runs (CAP4, Adaptive,
Adaptive2_16, RA128); RAdaptive without weight rows is bit-identical to
Adaptive. Mechanism check on the B4c failure (a5_serial_B1_ctx1K s9,
diagnosis seed): RA128 + RAdaptive 30.97 GB/s vs RA128 + Adaptive 20.2.

**Setup.** Same 41 traces, seeds 15–17. Baselines x 5 fixed; prior art
MOP4CLXORX{,H} + CAP4; KVX128{,H} x {Adaptive, RAdaptive}; RA128{,H} x
{RAdaptive, Adaptive, CAP4} on the 20 weight-region traces (elsewhere RA = the
proposal exactly). **2,328 runs, 0 failed** (cumulative 33,834); first sweeps
with 20 parallel jobs. Configs `configs/b4e{,_cand,_cand2,_ra}.yaml`; analysis
`analysis/plot_b4e.py`; outputs `results/b4e/{b4e_worlds.csv,
b4e_per_trace.csv, b4e_worlds.png}`.

**Geomean vs oracle** (`b4e_worlds.csv`):

| config (v1 hash) | lock step (25) | lock step MS (16) | drift 2% (16) | MoE drift | decode drift | traces < oracle, drift | worst seed, drift |
|---|---|---|---|---|---|---|---|
| prior art (CAP4) | 1.296 | 1.611 | 1.008 | 1.012 | 1.136 | 3 | 0.733 |
| proposal (KVX128 + Adaptive) | **1.435** | **1.727** | 1.071 | 0.950 | 1.153 | 6 | 0.872 |
| policy only (KVX128 + RAdaptive) | 1.432 | 1.721 | **1.081** | 0.955 | **1.178** | 6 | 0.872 |
| mapping only (RA128 + Adaptive) | 1.408 | 1.677 | 1.051 | 1.012 | 1.051 | 4 | 0.758 |
| **region-aware (RA128 + RAdaptive)** | 1.434 | 1.725 | 1.080 | **1.012** | 1.131 | **3** | 0.872 |

v3 hash (same order): proposal 1.401 / 1.663 / 1.076; region-aware 1.413 /
1.684 / 1.083; prior art 1.272 / 1.565 / 1.010.

**Findings.**
1. *The region-aware policy removes the B4c collapse.* a5_serial_B1_ctx1K:
   20.16 GB/s (mapping only) -> 30.84 (mapping + policy); lock step 30.8 /
   drift 29.8, i.e. prior-art level, vs 27.2 / 26.7 for the one-mapping
   proposal.
2. *Region-aware mapping + policy never loses to the proposal and fixes MoE*:
   equal in lock step (1.434 vs 1.435), +0.8% at drift (1.080 vs 1.071); MoE at
   drift 0.950 -> 1.012 (prior-art level); traces below the oracle at drift 6 ->
   3. The overall gain is small because MoE / weight traffic is a minority of
   the trace set and the KV part is unchanged.
3. *The policy alone does most of the overall gain at drift* (1.081) via the
   decode step (1.153 -> 1.178) but does not fix MoE (0.955): the mapping is
   what fixes MoE, the policy is what makes the mapping safe.
4. *v3's robustness did not hold on these seeds.* MoE E8 T1 lock step: v3
   22.1 GB/s vs v1 37.6 (v3 0.885 worst seed in lock step MS, v1 1.023). With
   2 of 8 aligned experts active, any linear row hash maps some expert pairs to
   colliding bank groups; which pair a seed draws decides it (B2 and B4b2: v1
   failed; B4e: v3 failed). At 2% drift the versions are equal (1.071–1.083).
   Conclusion: the hash version is a lock-step lottery, not a design lever;
   v1 stays the reported version.

**Final design** (1 channel): KVX128 (v1) + AdaptiveCAP, with the optional
region-aware extension (weights -> MOP4CLXORX layout, weight rows close after
4 and don't train), which fixes MoE at no cost elsewhere. B4f confirms both on
16 channels with fresh seeds.

## 2026-11-07 — B4d addendum: per-channel v3 and region-aware at 16 channels, seeds 12–14

**Setup.** Same 16-channel setting and seeds as B4d. Per-channel KVX128H /
MOP4CLXORXH x {Adaptive, CAP4} (`configs/b4d_v3.yaml`, 492 runs) and
per-channel RA128{,H} x {RAdaptive, Adaptive, CAP4} plus KVX128{,H} x RAdaptive
on the 20 weight-region traces (`configs/b4d_rp.yaml`, 480 runs). **972 runs,
0 failed.** Non-weight traces are filled from KVX128<s> (exact there).
`analysis/plot_b4d.py` now reports both.

| config (per-channel, 32 B channel interleave) | lock step | lock step MS | drift 2% | MoE lock / drift | decode lock / drift |
|---|---|---|---|---|---|
| prior art v1 (CAP4) | 1.112 | 1.308 | 0.953 | 4.00 / 1.38 | 1.02 / 1.02 |
| prior art v3 (CAP4) | 1.159 | 1.347 | 0.965 | 5.04 / 1.46 | 0.97 / 1.01 |
| proposal v1 (KVX128 + Adaptive) | 1.462 | 1.926 | 1.226 | 6.08 / 1.66 | 1.60 / 1.44 |
| proposal v3 | 1.510 | 1.940 | 1.275 | 5.64 / 1.87 | 1.71 / 1.48 |
| proposal v1 + RAdaptive | 1.470 | 1.942 | 1.237 | 6.08 / 1.66 | 1.63 / 1.48 |
| region-aware v1 + RAdaptive | 1.251 | 1.509 | 1.063 | 4.00 / 1.38 | 1.10 / 1.12 |
| region-aware v3 + RAdaptive | 1.322 | 1.575 | 1.074 | 5.04 / 1.46 | 1.06 / 1.11 |

**Findings.** (1) Per-channel region-aware mapping is *worse* than the
proposal at 16 channels (−14% lock step, −13% drift). Its MoE number is
exactly prior art's, so the whole gap is MOP4CLXORX vs KVX128 on weight
regions: at 16 channels the KVX layout serves expert weights 1.2–1.5x better.
At 1 channel (B4e) it was the other way round. Mechanism not investigated.
(2) RAdaptive on the proposal's own mapping is a small, consistent gain
(+0.5% lock, +0.9% drift, from the decode step). (3) Per-channel v3 is +3.3% /
+4.0% over v1 here.

## 2026-11-07 — B4f: final 16-channel confirmation, fresh seeds 18–20

**Purpose.** B4d picked the per-channel layout after seeing its results, so it
is re-tested here on seeds never used for a choice. **These are the final
16-channel numbers.** Baselines (RoBaRaCoCh / MOP4CLXOR, 32 B and 256 B channel
interleave x 5 fixed policies; oracle = best per trace), prior art
MOP4CLXORX{,H} + CAP4, proposal KVX128{,H} x {Adaptive, RAdaptive},
region-aware RA128{,H} + RAdaptive (weight traces; filled from KVX128<s> +
Adaptive elsewhere). **3,192 runs, 0 failed** (cumulative 37,998). Configs
`configs/b4f{,_pa,_kv,_ra}.yaml`; analysis `analysis/plot_b4f.py`; outputs
`results/b4f/{b4f_worlds.csv, b4f_per_trace.csv, b4f_worlds.png}`.

**Geomean vs oracle** (`b4f_worlds.csv`):

| config | lock step (25) | lock step MS (16) | drift 2% (16) | drift GB/s | MoE lock / drift | decode lock / drift | worst seed lock / drift |
|---|---|---|---|---|---|---|---|
| best single baseline (MOP4CLXOR CAP4) | 0.868 | 0.888 | 0.836 | 212 | 1.00 / 0.92 | 0.94 / 0.95 | 0.55 / 0.43 |
| prior art v1 | 1.109 | 1.303 | 0.952 | 242 | 3.84 / 1.36 | 1.03 / 1.02 | 0.55 / 0.43 |
| prior art v3 | 1.163 | 1.353 | 0.958 | 243 | 4.95 / 1.43 | 0.98 / 1.01 | 0.55 / 0.43 |
| **proposal v1 (KVX128 + Adaptive)** | **1.460** | **1.921** | **1.220** | **310** | 5.98 / 1.66 | 1.61 / 1.45 | 0.55 / 0.43 |
| proposal v3 | 1.510 | 1.931 | 1.263 | 321 | 5.54 / 1.81 | 1.72 / 1.50 | 0.55 / 0.43 |
| proposal v1 + RAdaptive | 1.468 | 1.938 | 1.230 | 312 | 5.98 / 1.65 | 1.64 / 1.48 | 0.55 / 0.43 |
| region-aware v1 (RA128 + RAdaptive) | 1.245 | 1.499 | 1.055 | 268 | 3.84 / 1.36 | 1.11 / 1.12 | 0.55 / 0.43 |

**Findings.**
1. *B4d's per-channel result reproduces almost exactly on fresh seeds*: proposal
   v1 1.460 / 1.921 / 1.220 (B4d 1.462 / 1.926 / 1.226). Against prior art v1
   it is +31.6% in lock step, +47.4% lock step MS and +28.1% at 2% drift. Against
   the best single baseline it is +68% / +116% / +46%.
2. *Region-aware mapping loses at 16 channels* (confirms the B4d addendum):
   1.245 / 1.055, with MoE equal to prior art. So the region-aware *mapping* is
   a 1-channel finding only. At 16 channels the proposal's single layout is
   better for weights too.
3. *RAdaptive is a small, repeatable gain* on the proposal mapping: +0.5% lock
   step, +0.9% MS, +0.8% drift (B4d addendum: +0.5 / +0.8 / +0.9). Its one
   loss is a4_e8k2_t1_uniform_dr02 (−4%).
4. *v1 vs v3 is still a per-trace lottery.* v3 leads by about 3.4% geomean at
   16 channels on both seed sets. But per trace it swings both ways by up to
   2x (a4_e64k8_t16_uniform: v1 483 vs v3 242 GB/s; a4_e8k2_t16_uniform: v1 373
   vs v3 505). At 1 channel v3 lost in B4e. v1 stays the reported version, and
   v3 is noted as an equally valid choice.
5. *Remaining losses vs the oracle* are shared by every XOR mapper, including
   the MOP4CLXOR baseline:
   - Per-head KV at 16 channels: a3_B16_per_head_i256_dr02 0.43, a3_B64_per_head 0.49–0.63, a2_b16 per-head 0.67. Plain RoBaRaCoCh + CAP4/CAP8 reaches 157–237 GB/s there; all XOR mappers sit at about 100.
   - Uniform random: 0.74 vs RoBaRaCoCh.I256 + Closed.
   - a4_e8k2_t1_uniform_dr02: 0.84.

   These set the worst-seed ratios (0.55 / 0.43), which are the same for every
   candidate. Mechanism not investigated; it is a limitation to report.

**Final design** (for the write-up):
- KVX128 (v1 row hash) + AdaptiveCAP, applied per channel behind the default
  32 B channel interleave.
- Optional: the RAdaptive policy (weight rows close after 4 accesses and do
  not train the counter). It never hurts geomeans and adds about 1%.
- Region-aware mapping helps only at 1 channel (it fixes MoE under drift, B4e)
  and is not recommended for a multi-channel stack.

## 2026-11-07 — B7 2b / 2c: real vLLM inputs and real decode kernels (measurements)

**Model and setup.** The local dense Qwen model has no MoE routing, so a small
MoE was downloaded: **OLMoE-1B-7B-0125-Instruct** (64 experts, top-8, 16
layers, 16 KV heads x 128; 13 GB bf16). It matches the a4 e64k8 setting. vLLM
0.29 ran it offline, in-process and eager, with FLASH_ATTN, the Triton fused-MoE
backend (FlashInfer's CUTLASS MoE JIT-compiles for >15 min on sm_121), a KV
pool of 4,096 blocks of 16 tokens, and prefix caching on.

**2c, logs** (`real/log_vllm.py`; Alpaca prompts, continuous batching,
temperature 0.8). Monkeypatches record every running request's block table at
each scheduler step and every token's top-8 experts per layer.
`data/real/olmoe_b16.npz`: 400 prompts, max 16 sequences, 9,174 pure decode
steps. `olmoe_b64.npz`: 800 prompts, max 64, 4,016 steps. Statistics in
`real/analyze_log.py` -> `results/b7c/log_stats.csv`:

| | B16 log | B64 log | synthetic assumption |
|---|---|---|---|
| consecutive block pairs | 5.1% | 4.2% | 0% (`scattered`) |
| mean contiguous run | 1.06 blocks | 1.05 | 1 |
| pool used | all 4,096 blocks | all | — |
| blocks shared by >1 sequence | 0 | 0 | 0 |
| median / p90 context | 288 / 640 tokens | 288 / 640 | 32–256 blocks of 16 (a3/a5) |
| routing entropy (1 = uniform) | 0.978 | 0.980 | 1 (uniform) / Zipf |
| hottest expert / mean load | 2.18 | 2.14 | 1 |
| distinct experts, 4 / 16 / 64 tokens | 25.4 / 53.1 / — | 25.7 / 53.1 / 63.5 | 26.5 / 56.4 / 64.0 |
| active-set overlap, consecutive steps | 0.75 | 0.93 | 0 |

So vLLM's free-block queue makes placement effectively random once requests
churn, and routing is close to uniform. Our synthetic assumptions hold for
both. What we do not model is strong step-to-step expert reuse; it cannot help
the L2, since a step's experts are ~650 MB.

**Real KV layout.** vLLM 0.29 / FLASH_ATTN on the GB10 allocates each layer
as `[4096 blocks][16 heads][16 tokens][K 128 | V 128]` (bf16; strides
65536 / 4096 / 256 / 1). A block is one contiguous 128 KB chunk, head-major,
with K and V side by side per token. This is not the split K / V region
layout the generator assumed. It was added as `--kv-layout vllm`: per-head
streams of 8 KB per block, one stream per (sequence, KV head), which is how
FlashAttention's decode grid divides the work.

**2b, NVBit.** NVBit 1.8.1 cannot load tool modules on the GB10 / driver 580
(`CUDA_ERROR_INVALID_SOURCE`), so 1.8.0 is used (`~/tools/nvbit180`). The tool
is our own, `bench/nvbit_amcas/` (built with `make`):
- It instruments only kernels matching `AMCAS_FILTER`, and only launches
  `AMCAS_SKIP .. +AMCAS_COUNT`.
- Mode 0 records warp entry and exit; mode 1 also records every global load
  (LDG / LDGSTS lane addresses).
- Every record carries `%globaltimer` and `%smid`.
- On 1.8.0, `nvbit_enable_instrumented(false)` does not undo an earlier
  enable, so the tool ends the process after the capture window. The first
  attempt without this wrote 100 GB.
- Check on the B7a microbenchmark: the tool's d is 0.046 (address mode) and
  0.020 (timing mode), against the benchmark's own 0.039–0.041; progress spread
  12.3 vs 11–13 KB.

Workload (`real/nvbit_vllm.py`): 16 sequences of ~650-token prompts, 32 greedy
tokens. Decode step 20 is captured. Its kernels are `flash_fwd_splitkv_kernel`
(grid 1x16x16 = 256 CTAs, one per (sequence, KV head)) and `fused_moe_kernel`
(Triton, 2,176 CTAs, two launches per layer). `real/analyze_nvbit.py` ->
`results/b7b/nvbit_*.csv`.
1. *Real access granule.*
   - Attention: each CTA reads **128 B contiguous runs** in time order
     (127.7 B on both captured layers). It loads K tiles, then V tiles, and K
     and V alternate every 256 B in the real layout.
   - MoE GEMMs: each working CTA reads a 2-D weight tile in **~280–300 B runs**.
     Expert weights are not long sequential streams, unlike our synthetic a4
     traces.
   - The B1 design point (128 B per bank) is what the real attention kernel
     issues.
2. *Concurrency.*
   - About 48 CTAs run at once, one per SM. Attention runs in ~5 waves and
     MoE in ~45 (many MoE CTAs hold empty tiles and exit at once).
   - Footprints: about 53 active experts (gate/up 445 MB, down 222 MB).
3. *Drift.*
   - Timing mode, 16 attention and 32 MoE launches, one full decode step.
     First-wave CTAs start within ~0.03 µs of each other. Their speed spread
     is **d ≈ 0.5** (`nvbit_timing_robust.csv`), against 0.016 for the
     microbenchmark's streaming CTAs.
   - CTAs that span a context switch are excluded. Another user's jobs held
     the GPU at 75–79%, so the GPU was time-sliced, and 9–18% of CTAs show a
     ~2 ms gap.
   - Caveats: instrumented kernels run ~4x slower than native, and the GPU was
     shared. But the same tool and conditions give the microbenchmark's d
     correctly.
   - Conclusion: real decode CTAs are far from lock step. The 2%-drift world
     is conservative, so B7b also replays at 20% drift.

Simulations of these inputs (B7c: real tables / routing vs synthetic twins;
B7b: the captured kernels' real address streams) follow in the next entry.

## 2026-11-07 — B7c / B7b: simulations on real inputs and real kernels

**B7c (step 2c): real block tables and routing vs synthetic twins.**
- *Traces:* `real/make_b7c_configs.py` writes 12 real-input traces (`r_`),
  each with a synthetic twin (`s_`) of the same geometry: scattered blocks,
  uniform routing, and the median real context of 288 tokens. The 12 are:
  - KV with the vLLM layout per head, B1 / B16 / B64;
  - KV with the split layout, B16 whole and B16 per-head with 256 B interleave;
  - MoE with 1 / 4 / 16 / 64 tokens (12 MiB experts);
  - mixed serial B16 / B64 and overlap B16.
- *Runs:* every trace in lock step and at 2% drift, seeds 21–23, HBM3 at 1 and
  16 channels. **5,808 runs, 0 failed.** Analysis `analysis/plot_b7c.py`, output
  `results/b7c/b7c_worlds.csv`.

Geomean vs oracle (all 12 traces of each kind; proposal = KVX128 + Adaptive):

| channels / world | proposal real | proposal twin | prior art real | proposal vs prior art (real) |
|---|---|---|---|---|
| 1 / lock step | 1.277 | 1.363 | 1.090 | +17.1% |
| 1 / drift 2% | 1.026 | 1.033 | 1.025 | +0.1% |
| 16 / lock step | 2.029 | 2.099 | 1.335 | +52.0% |
| 16 / drift 2% | 1.295 | 1.313 | 0.889 | +45.7% |

1. *Real placement and routing do not change any conclusion.* Real and twin
   agree within 1–7% in every cell, and the ranking of designs is identical.
   The proposal leads prior art by the same margins as on synthetic inputs. At
   1 channel and drift the two are tied, as in B4a / B4e.
2. Region-aware mapping again helps only at 1 channel (1.046 vs 1.026 at
   drift) and hurts at 16 (1.112 vs 1.295). RAdaptive is again a small gain
   (16 ch drift 1.299).
3. The vLLM KV layout (K | V per token, per-head streams) behaves like the
   split layout for every design.

**B7b (step 2b): the captured kernels' real address streams.**
- *Traces:* from the NVBit captures (decode step 20, layer 0): FlashAttention
  split-KV (attn), the fused-MoE gate/up GEMM (moe13) and the down GEMM (moe2).
  Each comes in four forms: the captured global order (`_order`, timing slowed
  by instrumentation), and every CTA's real address order replayed 48 at a time
  in lock step at a 128 B turn (`_ctas`), at 2% drift and at 20% drift.
  Repeat reads, such as activations, are dropped as L2 hits.
- *Runs:* seeds 21–23, 1 and 16 channels. **1,368 runs, 0 failed.** Analysis
  `analysis/plot_b7b.py`, outputs `results/b7b/{b7b_per_trace.csv, b7b.png}`.

| | attention (4 traces) | MoE gate/up | MoE down | geomean (12) | vs prior art |
|---|---|---|---|---|---|
| 1 ch, proposal vs oracle | 1.87–3.00 | 1.14–1.48 | 1.19–1.48 | **1.596** | **1.66x** |
| 16 ch, proposal vs oracle | 1.00–1.19 | 0.70–0.92 | 0.68–0.94 | 0.883 | 1.18x |

4. *At 1 channel the proposal wins on every real kernel, at every drift level.*
   Row hit rate is 0.55–0.74, against 0.004–0.11 for the baselines and prior
   art on attention and MoE ctas traces. Real CTAs read 128–300 B runs, so a
   128 B run per bank keeps whole runs in one row, while the 32 B or MOP4
   layouts spread them over banks. The adaptive policy adds nothing here
   (mapping-only CAP4 is equal).
5. *At 16 channels the proposal beats prior art (1.18x) but not the oracle.*
   On MoE GEMM tiles (0.68–0.94) plain RoBaRaCoCh + Closed / CAP4 is best.
   Ramulator's 32 B channel interleave scatters each 128–300 B run over 4–10
   channels, so the per-channel layout sees only 1–2 requests per run (hit
   rate 0.08–0.3). This is the same limitation as per-head KV in B4f, now on
   real kernels. Attention still gains (1.00–1.19).
6. More drift lowers every design's lead (attn 1 ch: 2.21 -> 2.13 -> 1.87 at
   0 / 2 / 20%). At 20% drift, the level measured on the real kernels, the
   proposal still leads at 1 channel by 1.3–1.9x.

**What B7 changes for the write-up.**
- Synthetic placement and routing are validated by real vLLM inputs (B7c).
- The proposal's 128 B design point matches the real attention granule, and
  its 1-channel gain holds on real kernels (B7b).
- Real CTAs drift a lot (d ~ 0.5), so lead with the drift world.
- New limitation: at 16 channels, small (128–300 B) real runs are cut by the
  32 B channel interleave. The fix would be a coarser channel interleave
  matched to the run, for example 256 B channel granules with KVX inside.
  B4d's channel-aware `M` variants tried a version of that and lost on
  synthetic traces, so this is open. Cumulative runs: **45,174**.

## 2026-11-21 — B4g: non-linear row hash (v5), fresh seeds 24–26

**Why.** Every row hash so far (v1–v4) is linear: h(x) ^ h(y) = h(x ^ y). Two
lock-step streams whose rows keep the same XOR difference (aligned blocks /
experts advancing together) therefore either never share a bank or collide on
*every* row, which is the "hash lottery" of B2 / B4b2 / B4e (MoE E8 T1 drops to
0.57–0.88x on one seed in three). Idea: a non-linear hash makes collisions
transient instead of persistent.

**Design** (rule fixed a priori; tables drawn once from a fixed seed, never
re-drawn or tuned). v5, the "N" mappers `KVX128N` / `MOP4CLXORXN`
(`sim/dram_model.py`, `row_hash(version=5)`): row = hi7:lo7,
h = S0[lo] ^ S1[hi ^ lo], with S0 / S1 balanced random 7 -> 6-bit S-boxes
(seed 20261121), XOR-ed into bg0 bg1 ba0 ba1 sid pc like v1/v3. Hardware: two
128 x 6-bit ROMs (1.5 kbit) + 13 XORs. Checks: 98.4% of random (x, d) pairs
violate linearity (v1 / v3: 0%); every bank gets exactly 256 of the 16,384 rows;
bijective, exhaustive at 1 and 16 channels; v1 / v3 / prior-art remaps still
byte-identical to the stored B4f ones. Offline (in-order model, dev seeds 0–5
only): bank-group units per 64-request window, MoE E8 traces: v1 / v3 stuck at 8
of 16 on most seeds, v5 11.3–13.1 on every seed; minimum over all 96
multi-stream traces v5 10.2 vs 8.0. But on decode-step traces v1 often reaches
~14.5 where v5 gives ~11.8: a random-like hash never gives the perfect
separation a lucky linear one does.

**Setup.** The 41 traces (25 lock step + 16 multi-stream at 2% drift), seeds
**24–26** (fresh), HBM3 at 1 and 16 channels (per-channel mappers behind the
default 32 B interleave). Baselines x 5 fixed policies (with `.I256` at 16 ch);
prior art MOP4CLXORX{,H,N} + CAP4; proposal KVX128{,H,N} + Adaptive. **5,166
runs, 0 failed.** Plus v5 (MOP4CLXORXN / KVX128N x {CAP4, Adaptive}) on the B7
real-input (b7c, 1,152 runs) and real-kernel (b7b, 288 runs) traces, seeds
21–23, reusing the B7 baselines and v1 runs. **6,606 runs in total, 0 failed**
(cumulative 51,780). Configs `configs/b4g_{base1,base16,pa,kv}.yaml`,
`configs/b7b_n.yaml`, `configs/b7c_n{1,16}.yaml`; queue `sim/queue_b4g.sh`;
analysis `analysis/plot_b4g.py`; outputs `results/b4g/{b4g_worlds.csv,
b4g_per_trace.csv, b4g_seed_spread.csv, b4g_b7.csv, b4g_worlds.png}`. B7 CSVs
backed up as `results/b7{b,c}/results.pre_b4g.csv` before appending.

**Proposal (KVX128<v> + Adaptive), geomean vs oracle** (`b4g_worlds.csv`):

| channels | hash | lock step (25) | lock step MS (16) | drift 2% (16) | MoE lock / drift | decode lock / drift | seeds >10% behind best hash (lock) |
|---|---|---|---|---|---|---|---|
| 1 | v1 | 1.417 | 1.693 | **1.079** | 1.43 / 0.96 | **1.99** / 1.17 | 4 |
| 1 | v3 | **1.427** | **1.709** | 1.076 | **1.54** / 0.95 | 1.92 / 1.17 | **0** |
| 1 | v5 | 1.391 | 1.647 | 1.073 | 1.40 / 0.95 | 1.86 / 1.16 | 7 |
| 16 | v1 | 1.450 | 1.904 | 1.235 | 5.77 / 1.70 | 1.59 / 1.45 | 20 |
| 16 | v3 | **1.524** | **1.959** | **1.288** | 5.76 / **1.94** | **1.72** / **1.49** | **6** |
| 16 | v5 | 1.495 | 1.925 | 1.257 | **5.94** / 1.82 | 1.65 / 1.47 | 11 |

Prior art (MOP4CLXORX<v> + CAP4), lock / drift: 1 ch v1 1.284 / 1.017, v3 1.284 /
1.015, v5 1.264 / 1.013; 16 ch v1 1.091 / 0.961, v3 1.167 / 0.967, **v5 1.225 /
0.974** (lock step MS 1.484 vs 1.269 / 1.363).

**B7 real traces** (`b4g_b7.csv`, proposal v5 / v1): b7c 1 ch real lock 0.975,
drift 1.000; 16 ch real lock 0.955, drift 0.992; b7b (real kernels) 0.999 at 1 and
16 ch. Prior art v5 vs v1 on b7b 16 ch: 0.827 vs 0.748 vs oracle.

**Findings.**
1. *v5 removes the persistent-collision failure.* MoE E8 T1, 1 ch lock step,
   seed spread (min/max over seeds): v1 0.572 (seed 26: 21.5 GB/s), v5 0.989
   (28.6–29.0 on every seed). Its seed spread is the tightest of the three
   hashes on most MoE traces (e.g. E64 T4 zipf 0.970 vs 0.909 / 0.955).
2. *But it also removes the lucky case, so it is lower on average than the best
   linear hash.* On the same trace v1 gets 37.5 GB/s on the seeds where its
   collision misses; v5 never does (any two streams share a bank on ~1/64 and a
   bank-group unit on ~1/16 of rows). At 1 channel v5 is 1.8% below v1 in lock
   step (MoE −2%, decode step −6.7%: a5_serial_B16_ctx1K_i256 −13%,
   a4_e8k2_t16 −9%) and equal at drift (1.073 vs 1.079).
3. *At 16 channels v5 beats v1 but not v3*: +3.1% lock step / +1.8% drift over
   v1, −1.9% / −2.4% vs v3. It is the best hash for prior art at 16 ch (+12% lock
   step over v1), where the linear hashes alias expert rows across channels.
4. *At 2% drift the hash version barely matters* (1 ch: 1.073–1.079), as in
   B4b2: the persistent collisions v5 removes only exist in lock step.
5. *On real traces v5 = v1 within 0–5%* (b7b real kernels identical; b7c lock
   step −2.5 / −4.5%, drift −0 / −1%).
6. v3 was the best or tied-best hash at both channel counts on these seeds, and
   is never >10% behind the best hash at 1 ch. Its B4e failure (MoE E8 T1 seed
   collapse) did not recur here (seed spread 0.980).

**Conclusion.** The non-linear hash does what it was designed to do (the
worst-case collapse is gone, and seed-to-seed variation is the smallest) but it
does not improve average bandwidth: it trades the best case for the worst case.
Reported design stays KVX128 v1 + AdaptiveCAP (the user's choice); v5 goes in the
write-up as the "robust" option and as the explanation of the lottery
(linearity makes collisions persistent). Across B4f + B4g, v3 is the best
average performer at 16 channels (+3–4% over v1 on both seed sets).

## 2026-11-21 — B4h dev screen: per-channel run size and channel granule at 16 channels (seeds 18–20, choice only)

**Hypothesis.** B1 chose the 128 B run at 1 channel. At 16 channels the 32 B
channel interleave already spreads consecutive data over 16 controllers, and it
dilutes strides by 16x: a per-head read stream (256 B pieces, 2 KB apart) reaches
each channel every 4th channel-local unit, so it never stays inside a 4-unit
(128 B) run, but stays 4 accesses inside a 16-unit (512 B) one. So the run should
grow with the channel count (or the channel granule should be coarser).

**Setup.** B4f traces and seeds 18–20 (already spent; used only to choose), HBM3
x 16 channels, v1 row hash. Candidates: per-channel KVX256 / KVX512 / KVX1024
(run 8 / 16 / 32 columns; `KVX1024` added to `dram_model`), and KVX128 behind a
128 B / 256 B channel interleave (`KVX128.I128` / `.I256`, new "ilv" kinds), each
x {Adaptive, Adaptive4_32}. Baselines and KVX128 + Adaptive reused from B4f.
**1,230 runs, 0 failed** (cumulative 53,010). Config `configs/b4h_dev.yaml`
(exp b4f; CSV backed up as `results/b4f/results.pre_b4h.csv`).

| candidate (16 ch, + Adaptive) | lock step | drift 2% | classic | KV single | KV batched | MoE | decode | per-head KV traces |
|---|---|---|---|---|---|---|---|---|
| KVX128 (B4f proposal v1) | 1.460 | 1.220 | 0.86 | 0.88 | 1.08 | 5.98 | 1.61 | 0.43–0.89 |
| KVX128H (v3) | 1.510 | 1.263 | 0.86 | 1.03 | 1.07 | 5.54 | 1.72 | 0.43–1.10 |
| KVX256 | 1.451 | 1.216 | 0.78 | 0.83 | 1.15 | 6.30 | 1.56 | 0.64–0.86 |
| **KVX512** | **1.471** | **1.274** | 0.69 | 0.80 | **1.33** | 6.27 | 1.56 | **0.99–1.30** |
| KVX1024 | 1.323 | 1.214 | 0.52 | 0.61 | 1.17 | 6.12 | 1.57 | 0.79–1.26 |
| KVX128.I128 | 0.970 | 0.991 | 0.85 | 0.66 | 0.56 | 4.01 | 0.89 | 0.22–0.43 |
| KVX128.I256 | 0.635 | 0.740 | 0.84 | 0.65 | 0.35 | 1.92 | 0.44 | 0.19–0.43 |

Adaptive4_32 (adds a cap of 32) helps only KVX1024 and never beats KVX512 +
Adaptive.

**Findings.** (1) The hypothesis holds: a 512 B per-channel run removes the
per-head KV limitation of B4f (0.43–0.67 -> 0.99–1.30 of the oracle) and lifts KV
batched 1.08 -> 1.33; drift world +4.4% over KVX128, lock step +0.8%. (2) It costs
single-stream traffic (classic 0.86 -> 0.69, KV single 0.88 -> 0.80): a lone stream
now stays 16 accesses in one bank instead of 4. (3) A coarser channel granule
loses badly again (as B4d's `M` variants): putting a run in one channel serialises
bursts on few controllers. Dropped.

**Choice for confirmation** (fixed now): KVX512 + Adaptive (v1 hash), plus
KVX512H (v3) as the pre-declared variant, on fresh seeds 27–29 at 16 channels and
on the B7 real traces (never used for a choice), against KVX128 v1 / v3, prior art
and the oracle.

## 2026-11-21 — B4h confirmation: KVX512 vs KVX128 at 16 channels (fresh seeds 27–29 + B7 real traces)

Setup: HBM3_16Gb_8hi × 16 channels (32 B CacheLineInterleave), 41 traces, seeds 27–29 (fresh).
Configs: KVX128 / KVX128H / KVX512 / KVX512H + Adaptive, MOP4CLXORX / XH + ClosedCAP4, oracle =
best of {RoBaRaCoCh, MOP4CLXOR} × {32 B, 256 B interleave} × 5 fixed policies. Plus KVX512 / KVX512H
on the B7 traces (b7b, b7c; seeds 21–23, 16 ch). 3,198 + 360 runs, 0 failed; cumulative 56,568.
Script: analysis/plot_b4h.py → results/b4h/.

Geomean vs oracle (16 ch):

| config | lock step | lock step MS | drift 2% |
|---|---|---|---|
| prior art v1 | 1.108 | 1.301 | 0.946 |
| KVX128 v1 | 1.455 | 1.910 | 1.219 |
| KVX128 v3 | 1.507 | 1.930 | 1.269 |
| KVX512 v1 | 1.469 | 2.066 | 1.262 |
| KVX512 v3 | 1.485 | 1.947 | 1.309 |

- The dev-screen gain holds on fresh seeds: KVX512 v1 is +0.9% (lock step), +8.2% (lock step MS), +3.6% (drift) over KVX128 v1.
  Per-head KV traces go from 0.43–0.72× oracle to 0.95–1.34×; worst trace ratio rises 0.55 → 0.60 (lock) and 0.43 → 0.75 (drift).
- The cost is single-stream traffic: classic 0.86 → 0.69 (a0_seq 539 → 347 GB/s), "whole" KV traces lose 10–35%.
- KVX128 v3 is still better than KVX512 v1 on plain lock step (1.507 vs 1.469); KVX512 v3 is best in drift (1.309).
- B7 real traces (never used for a choice): KVX512/KVX128 = 0.925 (real lock), 0.928 (real drift), 0.935 (twins),
  0.918 (attention kernels), but 1.337 on the MoE GEMM kernels (b7b all: 1.180).
- Verdict: KVX512 is a trade-off, not a replacement. It wins wherever many independent streams share a
  channel (per-head KV, MoE GEMMs) and loses on single sequential streams, which dominate the real KV
  traces. KVX128 stays the design; KVX512 is reported as the multi-stream/MoE variant at 16 channels.
  A run-size switch per region (or per traffic class) would be the way to keep both; not tested.
- Seeds 27–29 are now spent; next fresh seed is 30.

## 2026-11-21 — B4i: layout-aware mapping (KVP128 for split per-head KV regions) at 16 channels

Idea: KVX512 (B4h) wins on per-head KV because a per-head stream behind the 16-ch 32 B interleave
touches every 4th channel-local unit, but it loses on sequential traffic. KVP128 = KVX128 with its two
lowest fields swapped (unit bits 0-1 -> PC/SID, bits 2-3 -> column run; fixed bit permutation, so still a
bijection, checked exhaustively). Each bank still gets a 4-column run, spread over a 512 B block.

Dev screen (spent seeds 24-26, exp b4g, 1 + 16 ch; 492 runs): KVP128 alone is worse overall (16 ch
lock step 1.302 vs KVX128 1.450; 1 ch 1.326 vs 1.417), but 2.1-2.5x faster on the split-layout per-head KV
traces and +5% on sequential. Rule fixed then: the serving engine tags KV regions with the split per-head
layout; range registers (as in B4c) map those with KVP128, everything else with KVX128 ("LA").
Dev estimate 16 ch: 1.524 -> 1.677 (lock), 1.288 -> 1.418 (drift), v3 hash.

Confirmation (seeds 27-29, exp b4h, never used for this choice; 246 runs + B7 360 runs, 0 failed;
cumulative 57,666). Geomean vs oracle, 16 ch:

| config | lock step | lock step MS | drift 2% | worst trace (lock / drift) |
|---|---|---|---|---|
| prior art v1 | 1.108 | 1.301 | 0.946 | 0.55 / 0.43 |
| KVX128 v1 | 1.455 | 1.910 | 1.219 | 0.55 / 0.43 |
| KVX128 v3 | 1.507 | 1.930 | 1.269 | 0.56 / 0.43 |
| KVX512 v1 | 1.469 | 2.066 | 1.262 | 0.60 / 0.75 |
| LA v1 | 1.634 | 2.102 | 1.342 | 0.74 / 0.86 |
| LA v3 | **1.658** | **2.124** | **1.398** | 0.74 / 0.94 |

- LA v1 vs KVX128 v1: +12.3% lock step, +10.1% drift; KV single 0.885 -> 1.162, KV batched 1.067 -> 1.377;
  no other trace changes (they keep KVX128). Per-head traces: 0.43-0.90 -> 1.00-1.68x oracle.
- B7 (seeds 21-23, 16 ch): LA v1 / KVX128 v1 = 1.040 (real lock), 1.046 (real drift), 1.053 (twins);
  the one real split-head trace goes 0.69 -> 1.10x oracle (drift 0.52 -> 0.89). b7b kernels have no
  split-head KV, so LA = KVX128 there. Observation only (not a choice): KVP128 alone is +19% on the b7b
  kernels (like KVX512, B4h); a rule for GEMM weight regions would need its own fresh test.
- Caveat: each trace has one KV layout, so LA is evaluated per trace (= one region register covering the
  KV region). The mixed a5/r_mix traces use the vLLM layout and keep KVX128. Only at 16 channels; at 1 ch
  the per-head stride is not diluted and KVP128 gives nothing (dev: per-head traces equal or 0.63x).
- Verdict: adopt as the 16-channel recommendation: KVX128 + AdaptiveCAP, with KVP128 for split per-head
  KV regions. Seeds 0-29 used; next fresh seed is 30.

## 2026-11-30 — B8: final confirmation on fresh seeds 30–32, and NVBit drift on an idle GPU

**Why.** Before the final evaluation (Dec 3): (a) the B7 2b drift (d ≈ 0.5) was
measured while another user's jobs time-sliced the GPU; (b) the headline numbers
came from three seed sets (1 ch B4e 15–17, 16 ch B4f 18–20, LA B4i 27–29).

**B8a, NVBit timing on an idle GPU** (`sim/queue_b8.sh`, `real/drift_clean.py` ->
`results/b8/nvbit_drift.csv`). Same workload and window as B7 2b (decode step 20,
FlashAttention launches 432–447, fused-MoE 864–895, AMCAS_MODE=0), 3 repeats; GPU
utilisation 0–4% during every capture. `drift_clean.py` reproduces the old
hand-made `nvbit_timing_robust.csv` exactly on the old captures.

| capture | kernel | context-switched CTAs | d first wave (median) | d IQR-based |
|---|---|---|---|---|
| B7 2b (shared GPU) | attn / moe | 16.3% / 7.3% | 0.51 / 0.49 | 0.57 / 0.91 |
| B8 r1 | attn / moe | 0% / 0% | 0.54 / 0.54 | 0.49 / 0.84 |
| B8 r2 | attn / moe | 0% / 0% | 0.55 / 0.50 | 0.48 / 0.83 |
| B8 r3 | attn / moe | 0% / 0% | 0.51 / 0.54 | 0.52 / 0.85 |

Clean captures, same drift: d ≈ 0.5 is real, not a time-slicing artefact. The
B7b replay levels (0 / 2 / 20%) stay as they are; the caveat is removed.

**B8b, fresh seeds 30–32** (configs `configs/b8_{base1,base16,pa,kv,kvp}.yaml`,
analysis `analysis/plot_b8.py` -> `results/b8/{b8_worlds.csv, b8_per_trace.csv}`).
**4,305 runs, 0 failed** (cumulative 61,971). Geomean vs oracle:

| channels | config | lock step (25) | lock step MS (16) | drift 2% (16) | vs prior art lock / drift | worst lock / drift |
|---|---|---|---|---|---|---|
| 1 | best single | 0.942 | 0.977 | 0.943 | 0.73 / 0.93 | 0.56 / 0.72 |
| 1 | prior art | 1.290 | 1.599 | 1.011 | 1 / 1 | 0.56 / 0.74 |
| 1 | **proposal** | **1.426** | **1.710** | **1.080** | **+10.5% / +6.9%** | 0.74 / 0.88 |
| 16 | best single | 0.868 | 0.889 | 0.838 | 0.78 / 0.88 | 0.55 / 0.43 |
| 16 | prior art | 1.113 | 1.311 | 0.957 | 1 / 1 | 0.55 / 0.44 |
| 16 | **proposal** | **1.464** | **1.930** | **1.235** | **+31.5% / +29.1%** | 0.56 / 0.44 |
| 16 | **proposal + LA** | **1.643** | **2.123** | **1.361** | **+47.6% / +42.2%** | 0.75 / 0.88 |

Drift-world geomean bandwidth at 16 ch: prior art 241, proposal 311, + LA 342 GB/s.

**Findings.** Every number reproduces the earlier seed sets within 1.5%: 1 ch
proposal 1.426 / 1.080 (B4e 1.435 / 1.071), 16 ch 1.464 / 1.930 / 1.235 (B4f
1.460 / 1.921 / 1.220), LA 1.643 / 2.123 / 1.361 (B4i 1.634 / 2.102 / 1.342), prior
art 1.113 / 0.957 (B4f 1.109 / 0.952). These are now the headline numbers for
the final evaluation. Seeds 0–32 used; next fresh seed is 33.

## 2026-12-01 — B9: run size per region for weights at 16 channels (not adopted)

**Why.** The weakest result is real MoE GEMMs at 16 channels (0.88× oracle on the
B7b kernels; KVX128 0.80× on the MoE GEMM traces alone). B4h/B4i saw KVX512 (+34%)
and KVP128 (+19%) help those kernels as whole-trace mappings.

**Design.** New region mappers in `sim/dram_model.py`: `RWP128` (KV -> KVX128,
weight / expert regions -> KVP128) and `RWX512` (weights -> KVX512), per channel,
v1 hash; regions from the trace meta as in B4c. Exhaustive bijection check at 16
channels: both True. Only the 20 traces with weight regions (moe / mixed) are run.
**Decision rule fixed before any result** (in `configs/b9_*.yaml`): on dev seeds
24–26 pick the candidate with the higher geomean vs KVX128 + Adaptive over the 20
weight traces, both worlds; adopt only if > 1.00. Judged on seeds 30–32 and the B7
traces. B7b kernels: the MoE GEMM traces read only expert weights, so the rule
there = KVP128 / KVX512 on the moe traces (runs from B4h / B4i). 408 runs, 0 failed
(cumulative 62,379); `sim/queue_b9.sh` (10 jobs, MEMMAX=60G), analysis
`analysis/plot_b9.py` -> `results/b9/{b9_dev,b9_conf,b9_b7}.csv, b9_summary.txt`.

| ÷ KVX128 + Adaptive, weight traces, 16 ch | dev 24–26 | fresh 30–32 | real inputs (B7c, lock / drift) | real MoE kernels (B7b) |
|---|---|---|---|---|
| RWP128 (weights -> KVP128) | 0.719 | 0.724 | 0.740 / 0.754 | **1.385** (0.80 -> 1.10× oracle) |
| RWX512 (weights -> KVX512) | 0.971 | 0.981 | 0.960 / 0.958 | **1.337** |

Dev split (RWX512): MoE lock +5%, MoE drift −6.5%, mixed −3 to −5%.

**Verdict.** Rule -> RWX512 at 0.971 < 1: **not adopted.** Fresh seeds and real
inputs agree. The gain is real but only for the real GEMM kernels, which read 2-D
weight tiles (~300 B runs); the synthetic and logged-routing expert traffic is
long sequential streams, where KVX128 is already ~6× the oracle and a longer or
spread run costs. A weight layout chosen per kernel shape (tile vs stream) is
future work; it would need tile-shaped weight traces to judge fairly.

## 2026-12-20 — Part C starts. C0: CAP4 equivalence check; C1: headroom from existing data

Plan: `KVX128_AdaptiveCAP_Run_Plan.docx` (v2). Terms: BPT = best-per-trace
baseline (the old "oracle"); "oracle" now means only a true upper bound.

**C0** (`configs/c0_cap4_check.yaml`, results `results/partC_row_predictors/c0_cap4_equivalence_check/`,
`analysis/c0_cap4_check.py`). 41 traces x seed 33 x {KVX128, MOP4CLXOR} x {1, 16} ch x
{ClosedCAP4, Adaptive4_4} = 328 runs, 0 failed, ~10 min. **PASS**: all 164 pairs identical
(row hits, misses, conflicts, cycles, bandwidth, latency). AdaptiveCAP's code path adds no
side effects; new policies built on it are comparable with CAP4. Also in Phase 0: sweep.py
now rejects duplicate entries on any axis; ramulator_patches/ already matched both builds.

**C1** (`analysis/c1_headroom.py`, results `results/partC_row_predictors/c1_headroom_existing_data/`,
no new runs). KVX128 + A0 vs the best fixed policy picked per trace (Level 1 policy oracle):

| data | lock step | 2% drift | all | traces fixed > A0 by 3% | traces A0 > fixed by 3% |
|---|---|---|---|---|---|
| B4b 1 ch, 41 traces, s3-5 | 1.026 | 1.016 | 1.022 | 7 | 0 |
| B2 1 ch, 25 traces, s0-2 | 1.023 | – | 1.023 | 5 | 1 |
| B4d 16 ch (only CAP4 available) | 0.987 | 1.009 | 0.996 | 2 | 2 |

- Average Level 1 headroom is small (~2%) and reproduces across seed sets, but it is
  concentrated: a0_rand 1.35x (Closed; A0's lowest cap of 4 is too high, A0-2 gets 1.45x),
  a3_B4_whole 1.12x, a5_serial_B1 1.08x, a4_e8k2_t16 drift 1.06x (all CAP4), a1_c4K 1.06x (CAP8).
- Cause on the CAP4 traces: over-promotion. 18-36% of A0's cap closes are "premature"
  (the same row reopens next; median over traces 2%), so A0 votes banks up to cap 8/16, but
  holding rows longer costs other streams more (151k early conflict closes on a3_B4_whole).
  Banks end spread over all levels (e.g. 32|0|32, 7|2|55): the reopen signal ignores the
  cost of holding the row. A training-rule problem, which A1/A2 and the arrival-order label target.
- A0 never beats the best fixed cap by more than 3% on any trace (1 ch): so far there is no
  sign that adapting *within* a trace pays off. Only the look-ahead oracle (C3) can tell.

## 2026-12-20 — C2: directed tests of the row-closure policies

**New code.** Ramulator (`~/ramulator2`, backed up in `ramulator_patches/ramulator2/`): an
`on_arrive(req)` hook on the row-policy interface (called when a demand request is buffered)
and a new policy `PredCAP` (`pred_cap.cpp`) with modes a0 (A0 re-implemented, for logging),
a1 (two 2-bit counters per bank, P4 and P8, judged by the next request to the bank in
ARRIVAL order) and a2 (A0 with the plan's two rule changes); optional per-close log.
`run_one.py`: policies `PA0`, `PA1`, `PA2` (+ `_lo_hi`), `--policy-log`; per-channel policy
counters are now summed (before, every channel wrote the same file, so older multi-channel
`pol_*` columns hold one channel only; headline numbers are unaffected).
Check (`sim/verify_predcap.py`, 64 runs on B8 / C0 traces): rebuilt AdaptiveCAP reproduces B8
exactly, PA0 == AdaptiveCAP, PA1_4_4 == PA2_4_4 == CAP4 (C0); **64/64 identical**. Old
binaries kept as `libramulator.so.bak-20261220` and `_ramulator.so.bak-20261220`.

**C2** (`sim/c2_directed.py`, results `results/partC_row_predictors/c2_directed_tests/`, 88 runs,
5 s). Single bank, fresh row per run, 64 repetitions per motif, 16 padding runs at the end.
Each run classified from the close log: exact (one activation, policy closed it at its end),
late (left open until the next row forced it), split (closed too early, reopened). Checks:
PredCAP fixed caps == ClosedCAP 24/24, rows closed in trace order, 0 unclassified runs.

| test | CAP16 | A0 | A1 | A2 | A0-2 | (cycles vs best policy) |
|---|---|---|---|---|---|---|
| stable 4 / 8 / 16 | 1.00 / 1.00 / 1.00 | 1.00 / 1.02 / 1.03 | 1.00 / 1.00 / 1.00 | 1.00 / 1.54 / 1.49 | 1.00 / 1.54 / 1.04 | |
| disturbance | 1.00 | 1.01 | 1.00 | 1.54 | 1.01 | |
| alternating 4,16 | 1.00 | 1.57 | 1.01 | 1.58 | 1.45 | |
| phase shift | 1.00 | 1.01 | 1.00 | 1.23 | 1.02 | |
| loop 12 | 1.00 | 1.50 | 1.00 | 1.51 | 1.51 | |
| random 4/8/16 | 1.00 | 1.25 | 1.08 | 1.41 | 1.25 | |

Phase shift, runs until 3 exact closes in a row after a switch (32 = never): A0 0.6 (4->16) /
31.5 (16->4); A1 1.0 / 1.0; A2 32 / 1.1; CAP16 0.1 / 32.

- **A1 behaves as designed**: exact from the first repetition on stable 4, 8 and 16; adapts in
  one run both ways; never splits a 12-run (picks cap 16); one short run does not disturb it.
- **A0 never comes back down** (16->4 lag 31.5 of 32): early closes below half the cap are
  ignored and confirmations count only at the lowest level. This is the over-promotion C1 found
  on real traces. A0 also splits every 12-run (stuck at cap 8) and every 16 in 4,16 alternation.
- **A2 as specified is broken**: stuck at cap 4-8, splits every 8- and 16-run. The leftover
  fragment of a split run (closed by the next row's conflict) counts as "the run ended early"
  and votes down, cancelling the premature-close vote up. Fix to test: no down-vote for an
  early close of a reopened fragment (call it A2r).
- **A0-2 cannot learn 8** (splits every 8-run): with its 2/4/8/16 ladder the half-cap rule
  cancels the up-vote at cap 4. Explains part of its ~2% loss in C1.
- A1 and A1-2 are identical here (all runs >= 4); A1-2 matters for random reads (C3).
- Caveat: one bank and one stream, so holding a row open costs almost nothing and CAP16 has the
  best cycles everywhere. C2 tests what each policy learns, not bandwidth; that is C3.
- Not run (gated on C3, as planned): periodic, gradual, across-bank and mixed tests.

## 2026-12-22 — A2r built; C2 rerun

**New code.** PredCAP mode `a2r` (`pred_cap.cpp`, run_one policy `PA2R[_lo_hi]`): A2, except an
early close of a *fragment* (an activation that reopened the row the policy had just closed at
its cap) does not move the counter down. New counter `fragment_close` (pol_fragment_close).
Check: `sim/verify_predcap.py` now also checks PA2R_4_4 == CAP4 (C0): **80/80 identical**, so
the rebuild left A0/A1/A2 unchanged. C2 rerun: all old rows identical to before.

| test (cycles vs best) | A0 | A1 | A2 | **A2r** | A2r split runs |
|---|---|---|---|---|---|
| stable 8 / 16 | 1.02 / 1.03 | 1.00 / 1.00 | 1.54 / 1.49 | **1.02 / 1.03** | 3% / 5% |
| disturbance | 1.01 | 1.00 | 1.54 | **1.09** | 16% (the 16-run after each short run) |
| alternating 4,16 | 1.57 | 1.01 | 1.58 | **1.31** | 51% |
| phase shift | 1.01 | 1.00 | 1.23 | **1.02** | 3%; lag 2.7 (4->16) / 3.0 (16->4) |
| loop 12 | 1.50 | 1.00 | 1.51 | **1.28** | 53% (alternates late / split) |
| random 4/8/16 | 1.25 | 1.08 | 1.41 | **1.23** | 33% |

- **Fixes stable 8/16** (A2's failure) and phase shift: adapts both ways in ~3 runs, where A0
  never comes back down (lag 31.5).
- **Still fails disturbance and loop 12.** Every early close that is not a fragment still votes
  down, and one vote crosses a level (the counter sits just above a level boundary after an
  up-vote). Disturbance: the short 4-run drops cap 16 -> 8, so the next 16-run splits (then
  recovers). Loop 12: cap 16 -> early close at 12 -> cap 8 -> split -> up -> cap 16 -> ...
- A1 is still the only policy that passes every test. A2r goes into C3 as specified.

## 2026-12-22 — Policy oracle built and checked

**New code.** PredCAP mode `oracle` + param `arrivals_out` (any mode: one line `bank row` per
arrival) and `arrivals_in`. run_one policies `Oracle` / `OraclePRE` run two passes: pass 1 =
CAP4 recording each controller's arrival sequence, pass 2 = oracle replay (files deleted after;
wall_s covers both, ~2x a normal run). Oracle rule, after each access: keep the row open if a
buffered unserved request hits it (FR-FCFS serves it next); else close if another row is
buffered; else close unless the next request to arrive at the bank is the same row. No cap.
Every replayed arrival is checked against the recording (`pol_oracle_mismatch`).
`Oracle` closes with RDA/WRA (like CAP and the predictors), else PREpb when nothing is buffered;
`OraclePRE` (`oracle_ap=0`) closes only with injected PREpb. verify_predcap: still 80/80.

**C2 check (passes).** Both oracles: 0 conflicts, 0 premature closes, 0 mismatches; every run
exact except the 1-in-64 run split by refresh that every policy has; best of the two = the
fastest policy on all 8 tests. Oracle alone is 0.5% slower than CAP16 on loop12 / alternating
and 0.3% faster on stable8; OraclePRE equals CAP16 to the cycle on all non-stable8 tests. So the
gap is Ramulator's RDA-vs-PRE timing, not the decisions. Use max(Oracle, OraclePRE) as headroom.

**Smoke test (not a result set; seed 33 C0 traces, KVX128; speed-up vs A0).**

| trace | ch | CAP4 | best fixed / Closed | A1 | Oracle | OraclePRE |
|---|---|---|---|---|---|---|
| a3_B4_whole | 1 | 1.131 | CAP4 1.131 | 1.090 | **1.172** | 1.171 |
| a3_B4_whole | 16 | 1.010 | CAP4 1.010 | 1.016 | **1.040** | 1.035 |
| a3_B64_per_head | 1 | 1.000 | 1.000 | 1.000 | **1.016** | 1.001 |
| a3_B64_per_head | 16 | 1.000 | Closed 1.150 | 1.000 | **1.187** | 1.150 |
| a0_rand | 1 | 1.000 | CAP2 1.445 | 1.000 | **1.460** | 1.443 |
| a0_rand | 16 | 1.000 | Closed 1.135 | 1.000 | **1.201** | 1.134 |

Mismatch 0 everywhere (1 and 16 ch), so arrival order is indeed policy-independent here.
The oracle beats every fixed cap, Open, Closed and A0 on all six. First sign that headroom
over A0 is well above 3% on some traces; the gate itself is C3.

## 2026-12-22 — C3: pilot + gate

`configs/c3_pilot.yaml`, results `results/partC_row_predictors/c3_pilot_gate/`, summary
`analysis/c3_pilot.py` (c3_gate.csv, c3_cap_ceiling_diag.csv). 1 ch, KVX128, seed 33, 4 traces x
8 policies = 32 jobs, 0 failed, ~1 min. Traces chosen for the plan's classes: whole-block KV =
a2_b16_scattered_whole, split per-head KV = a2_b16_scattered_per_head, mixed MoE decode 2% drift
= a5_serial_B16_ctx1K_dr02, plus a3_B4_whole. A0 run as PA0. Checks: CAP4 == C0 on all 4;
oracle mismatch 0, premature 0.

Bandwidth vs A0 (headroom = max(Oracle, OraclePRE)):

| trace | CAP4 | A0-2 | A1 | A1-2 | A2r | Oracle | OraclePRE | headroom |
|---|---|---|---|---|---|---|---|---|
| KV whole block (a2_b16 whole) | 0.740 | 1.000 | 1.000 | 1.000 | 0.999 | 1.177 | 1.174 | **17.7%** |
| KV split per head (a2_b16 per_head) | 0.604 | 0.996 | 1.019 | 1.019 | 1.008 | 1.029 | 1.022 | 2.9% |
| mixed MoE decode, drift (a5 B16 dr02) | 1.001 | 0.965 | 1.001 | 1.001 | 0.989 | 1.007 | 1.001 | 0.7% |
| a3_B4_whole | 1.131 | 0.991 | 1.090 | 1.090 | 1.044 | 1.172 | 1.171 | **17.2%** |

**Gate by the plan's rule: PASS** (>= 3% on 2 of 4 traces). But the two big gaps are different:

- *Whole-block KV: a cap-ceiling effect, not prediction.* Rows hold ~30 accesses (the full 1 KB
  row); every ladder policy stops at 16 and splits each row (acc/act 15). Diagnostic (extra runs):
  CAP32 1.166, A1 with ladder 4..64 1.166 (acc/act 29.6), A0 4..64 only 1.066, Oracle 1.177. So
  raising cap_hi to 32 with A1 captures ~94% of the gap. Never seen before because B-series fixed
  caps stopped at 16.
- *a3_B4_whole: a real prediction gap.* CAP4 1.131 > A1 1.090 > A0 1.0; oracle 1.172 (+3.6% over
  the best existing, CAP4; +7.5% over A1). A1 4..64 does not help (1.084).
- Policies: A1 >= A0 on every trace (+0-9%), A1-2 == A1 here; A2r between A0 and A1 (worse than
  A0 on mixed MoE, 0.989); A0-2 never helps (0.965-1.0).
- Gate decision: to discuss with the user.

## 2026-12-24 — Gate step: A1 with cap 32, A3–A7 built, decide modes; C2 extended, C3 re-pilot

**A1 with cap 32** (PA1_4_32, PA1_2_32; 8 runs added to C3): closes the whole-block KV gap
(1.166 vs oracle 1.177, 0.9% left) and changes nothing elsewhere. a3_B4_whole still has 8.1% left
over A1-32 (3.5% over CAP4), so A3–A7 were built as recommended.

**Why a3_B4_whole is hard.** A1's prediction at the cap-4 boundary is right 98–99% of the time on
the other pilot traces but only 78% here (4 interleaved sequences).

**New code** (pred_cap.cpp, A1's framework: same boundaries, cap walk and arrival-order label):
a3 local history (2 bits -> 4 counters per bank and boundary), a4 GShare (6-bit channel history
XOR bank, 64 counters per boundary), a5 tournament (a3 vs a4, 2-bit selector per bank), a6 loop
count (repeated run length of same-row arrivals, seen twice -> exact cap up to cap_hi, else A1),
a7 TAGE-style (A1 base + tagged tables with 2/4/8 bits of local history). run_one: PA3..PA7.
New stat loop_cap (a6). Regression: C3 A0/A1/A2r/Oracle runs 24/24 identical, verify PASS,
old C2 rows identical.

**Bug found and made explicit: `decide`.** A boundary prediction that is resolved at once (next
request already buffered) retrains the predictor, and the cap was recomputed from the new state.
For a history predictor the index shifts, so the open row got the NEXT run's prediction (A3/A7
split 25% of the alternating runs). A1 mostly escapes it but gets a partial free look at the queue.
New param decide: legacy (old behaviour, default for a1 so earlier numbers still hold), peek
(recorded prediction until resolved, then the actual outcome: the controller uses its queue;
default for a3..a7), pure (recorded prediction only). run_one suffix P / N / L (PA1P_4_32,
PA7N_4_32).

**C2 extended** (sim/c2_directed.py): new tests periodic (4,4,4,16), gradual (4->16->4 in steps
of 2), across_banks (bank 0 4-runs, bank 1 16-runs), mixed (4 banks request-interleaved: stable
4, stable 16, alternating 4/16, loop 12). Mean cycles vs oracle over 12 tests: CAP16 1.002,
A0 1.215, A1 1.024, **A1P 1.002, A3/A4/A5 1.002, A7 1.003** (with peek C2 always has the next
request buffered, so prediction barely matters), A6 1.051; pure: A1N 1.056, A3N 1.052,
**A7N 1.034** (best predictor on its own; periodic 1.024 vs A1N 1.321).

**C3 re-pilot** (36 runs added, 76 total; caps 4..32; bandwidth vs A0):

| trace | CAP4 | A1-32 | A1P | A1N | A3 | A4 | A5 | A6 | A7 | A7N | oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KV whole block | 0.740 | 1.166 | 1.166 | 1.166 | 1.165 | 1.166 | 1.166 | 1.166 | 1.163 | 1.159 | 1.177 |
| KV split per head | 0.604 | 1.019 | 1.019 | 1.018 | 1.019 | 1.019 | 1.019 | 1.019 | 1.019 | 1.018 | 1.029 |
| mixed MoE drift | 1.001 | 1.001 | 1.001 | 0.999 | 1.002 | 0.999 | 1.001 | 0.998 | 0.997 | 0.997 | 1.007 |
| a3_B4_whole | 1.131 | 1.084 | 1.089 | 1.085 | 1.085 | 1.058 | 1.082 | **1.110** | 1.063 | 1.064 | 1.172 |

- **History does not close the a3_B4_whole gap.** Accuracy at the cap-4 boundary stays 77–79% for
  every predictor (A1 0.777, A3 0.788, A6 0.791, A7 0.767): the outcome history does not carry
  the information. Predictors keep rows open and raise conflicts (1.2–2.0% vs CAP4 0.7%); the
  oracle gets both more hits (0.846) and fewer conflicts (0.49%). Best real policy there is still
  CAP4 (1.131); A6 (loop) is the best predictor (1.110).
- Peek vs pure changes little on real traces (<0.5%).
- Reading: the remaining headroom needs information about which stream comes next, not a better
  outcome predictor; that points to Stage C (region / stream information).
- Note: results.csv here has no pol_loop_cap column (file older than the column; sweep keeps
  the existing header).

## 2026-12-24 — Stage A (C4a) and Stage B (C4b)

**Stage A** (`configs/c4a_1ch.yaml`, `c4a_16ch_kvx.yaml`, `c4a_16ch_kvp.yaml`; results
`results/partC_row_predictors/c4a_stageA_policies/`; 2,214 jobs, 0 failed, 00:44-01:10). Core set
CAP4, A0, A1-32, A1P-32, A6, A7, A7N, Oracle, OraclePRE on the reference mapping (KVX128 at 1 ch,
LA at 16 ch), 41 traces, seeds 33-35. Summary `analysis/c4ab_summary.py` (c4a_summary.csv,
c4a_by_class.csv, c4a_per_trace.csv). Geomean bandwidth vs A0 (traces >= 3% better / worse):

| policy | 1 ch | 16 ch |
|---|---|---|
| CAP4 | 0.951 (7 / 9) | 0.984 (2 / 4) |
| A1-32 | 1.024 (10 / 0) | 1.010 (2 / 0) |
| **A1P-32** | **1.024 (10 / 0)** | **1.012 (2 / 0)** |
| A6 | **1.037** (13 / 0) | 1.014 (13 / **10**) |
| A7 | 1.019 (8 / 0) | 1.004 (2 / 1) |
| A7N | 1.019 (7 / 0) | 1.001 (1 / 1) |
| headroom (oracle) | 1.051 | 1.090 |

- **A1P-32 is the safe winner**: never loses 3% on any trace at either channel count. Its gain
  comes from cap 32 (KV single seq +9.8% at 1 ch, a0_seq +18%) and the cap floor (chunked +3%).
- **A6 is high variance.** 1 ch: its extra over A1P is almost all a0_rand (1.448: it learns run
  length 1, which no ladder policy can do). 16 ch: +16% on mixed decode / overlap traces, but
  -8 to -16% on batched KV and MoE drift (a4_e8k2_t16_dr02 0.843): the arrival run length it
  learns is unstable when many streams interleave.
- **A7 / A7N do not beat A1.** Peek vs pure: < 0.5%.
- **Headroom is larger at 16 ch** (9.0%; mixed decode step 15-16%, chunked 9.8%) than at 1 ch
  (5.1%). A1P captures ~half of it at 1 ch and ~1/8 at 16 ch.

**Stage B** (`sim/c4b_queue.py` picked A6 and A1P-32 by the pre-declared rule: Stage A geomean
1.0258 / 1.0184; `configs/c4b_1ch.yaml`, `c4b_16ch.yaml`; results
`results/partC_row_predictors/c4b_stageB_mappings/`; 4,428 jobs, 0 failed, done 02:48).
Geomean vs A0 on the same mapping:

| policy | 1 ch MOP4CLXOR | 1 ch prior-art hash | 1 ch RoBaRaCoCh | 16 ch MOP4CLXOR | 16 ch prior-art | 16 ch RoBaRaCoCh |
|---|---|---|---|---|---|---|
| CAP4 | 1.021 | 1.024 | 0.560 | 1.005 | 1.006 | 0.870 |
| A1P-32 | 1.021 | 1.026 | 1.303 | 1.006 | 1.006 | 1.057 |
| A6 | 1.081 | 1.111 | 1.315 | 1.063 | 1.066 | 0.977 |
| headroom | 1.094 | 1.130 | 1.322 | 1.135 | 1.148 | 1.212 |

Vs the reference design (KVX128 / LA + A0), the best other combination is prior-art hash + A6:
0.995 at 1 ch and 0.726 at 16 ch; RoBaRaCoCh stays at 0.45-0.49.

- **The policy gain transfers to other mappings** (and is larger there, as those mappings leave
  more row locality to the policy), but **the mapping dominates**: no policy on another mapping
  reaches the reference at 16 ch (best 0.726). KVX128 / LA stays the design; the policy adds on top.
- A6 again high variance (RoBaRaCoCh 16 ch 0.977).
- Next: freeze candidates for Stage D after Stage C. Stage C (regions) is the main open lever: the
  16 ch headroom is concentrated in mixed decode steps (KV + weights).

## 2026-12-24 — Stage C (C4c): regions and training

**New code.** `traces/gen_trace.py`: mixed pattern `--order whole / per_head / mixed` (mixed = even
sequences whole, odd per head; existing a5 traces regenerate byte-identical). `sim/dram_model.py`:
region mappers RPX128 (KV KVP128, weights KVX128) and RPA128 (KV KVP128, weights MOP4CLXORX);
bijective at 1 and 16 ch. PredCAP `region_mode` shared / radaptive / separate + `weight_rows`
(run_one suffix -RA / -SEP; weight rows from the trace meta as for RAdaptive). Checks: PA0-RA ==
RAdaptive (B4e build) exactly on a test trace; shared mode reproduces C3 (24/24) and verify (80/80;
verify_predcap now regenerates missing traces, as b4g / b4h / b8 traces were deleted to free disk).

**Run** (`configs/c4c_r01.yaml`, `c4c_r23.yaml`; results `results/partC_row_predictors/c4c_stageC_regions/`;
analysis `analysis/c4c_regions.py`; 1,056 jobs, 0 failed, ~50 min). Six mixed decode-step traces
(KV order whole / split / mixed x serial / overlap, 2% drift), layouts R0 KVX128 and R1 RA128 at 1 and
16 ch, R2 RPX128 and R3 RPA128 at 16 ch on the four split-head traces; A0, A6, A1P-32 x shared /
radaptive / separate, plus oracles; seeds 33-35.

1. **Training mode vs shared** (same policy and layout): at 1 ch no effect (1.000). At 16 ch:
   A0 radaptive +0.4-1.3%, separate 0-0.7%; A1P-32 within +-0.4%; **A6 separate +0.6-2.4%, A6
   radaptive -4.5 to -7.4%** (fixing weight rows at CAP4 throws away what A6's loop count learns on
   weight streams).
2. **Layout vs R0**: R1 (weights on the prior-art hash) +2.6% at 1 ch but 0.71-0.73 at 16 ch (as B4c:
   region-aware mapping helps only at 1 ch). **R2 (split-head KV region on KVP128) +10-16% at 16 ch**
   for every policy. R3 0.79-0.82.
3. **Vs the reference R0 + A0 shared** (16 ch overlap / serial): R0 A6 shared 1.083 / 1.076,
   R0 A6-SEP 1.137 / 1.075; R2 A0 1.084 / 1.142; **R2 A6-SEP 1.257 / 1.241** (best). 1 ch: all
   R0 = 1.000, all R1 = 1.026.
4. **Adoption rule** (R0 / R1, four groups 1/16 ch x serial/overlap): R0 A6-SEP passes (mean 1.051,
   worst group 0.9996, worst trace 0.998) and R0 A6 shared passes (1.039); nothing else does. Caveat:
   these six traces are mixed decode steps, where A6 is strong; Stage A showed A6 losing up to 16% on
   10 of 41 traces at 16 ch, so adoption needs Stage D over all traces.
5. **Headroom** (oracle vs A0 shared, same layout): 1 ch 0.8-1.2%; 16 ch 16-27% (c4c_headroom.csv).
   A6-SEP closes a large part of it at 16 ch; region training alone (A0 / A1P with -RA / -SEP) does not.

## 2026-12-24 — Part C, Stage D (C4d): frozen candidates on held-out seeds 36-38

**Run** (`configs/c4d_1ch.yaml`, `c4d_1ch_ra.yaml`, `c4d_16ch_kvx.yaml`, `c4d_16ch_kvp.yaml`,
`c4d_16ch_r2.yaml`; results `results/partC_row_predictors/c4d_stageD_heldout/`; analysis
`analysis/c4d_heldout.py`; 1,818 jobs, 0 failed, done 13:59). All 47 traces (41 Stage A + 6 Stage C) on
fresh seeds. Setups frozen after Stage C. 1 ch, KVX128: A0 (reference), A1P-32, A6, A6-SEP,
RA128 + A0, oracle. 16 ch, LA: A0 (reference), A1P-32, A6, A6-SEP, LA-R2 + A6-SEP (RPX128 on the 4
split-head Stage C traces), oracle. `sim/run_one.py`: -SEP on a trace with no weight regions now
falls back to shared (all rows are KV, so the two modes are the same).
Groups: lock step vs 2% drift; the Stage C traces count as drift.

| setup | 1 ch vs A0 | worst trace | ADOPT | 16 ch vs A0 | worst trace | ADOPT |
|---|---|---|---|---|---|---|
| A1P-32 | 1.021 (dev 1.024) | 0.998 | yes, just (mean 1.0200) | 1.011 (dev 1.012) | 0.996 | no (gain < 2%) |
| A6 | 1.032 (dev 1.037) | 0.997 | yes | 1.018 (dev 1.014) | 0.843 | no (12 traces lose >= 3%) |
| A6-SEP | 1.032 | 0.997 | yes | 1.022 | 0.843 | no (same losers) |
| RA128 + A0 / LA-R2 + A6-SEP | 0.992 | 0.707 | no | 1.031 | 0.843 | no (same losers) |
| oracle (headroom) | 1.046 | | | 1.115 | | |

1. **The dev results hold on held-out seeds**: every gain is within 0.5% of its Stage A value and the
   seed spread is tiny (std <= 0.4%), so nothing was tuned to seeds 33-35.
2. **1 ch: A6 (= A6-SEP) passes the rule** (+3.2%, worst 0.997, no trace loses). A1P-32 passes only
   just. Without the four synthetic sanity traces (a0_*, where A6 gives 1.31x) A6 is +2.1% and
   A1P-32 +1.8% (below 2%). So A6 is the 1 ch candidate, with a margin of about 0.1%.
3. **16 ch: nothing passes.** A6 helps the mixed, chunked and Stage C traces (+5-11%) but loses 3-16%
   on 12 traces: KV batched B16/B64, MoE e8k2/e64k8, serial a5. A6-SEP and LA-R2 keep those losers;
   LA-R2 + A6-SEP has the best mean (1.031, Stage C traces 1.19) but the same worst trace (0.843). A1P-32
   never loses but gains only 1.1%.
4. **RA128 at 1 ch** gains on MoE (+6%) and the Stage C traces (+3%) but loses 26-29% on the 4 serial
   a5 traces, so it is not adopted.
5. **Headroom**: 1 ch 4.6% (A6 gets about 70% of it); 16 ch 11.5% (A6-SEP about 19%). The oracle
   never loses on any trace, so the 16 ch losses come from A6 mispredicting.
