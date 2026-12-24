# Hands-on: a real LLM on the GPU, its memory trace, and Ramulator

This is the pipeline behind B7 (real vLLM inputs and real decode kernels), done by hand, one
step at a time. Every command was checked on this machine (GB10, 2026-12-24). Run everything
from the project root:

```bash
cd ~/Documents/AMCAS_Project
```

## The picture

```
 vLLM + OLMoE-1B-7B            NVBit + our tool                 analysis                Ramulator
 (real model, real GPU)  -->   (records every load address  --> (per-CTA streams,  -->  (HBM3 memory system:
  real/nvbit_vllm.py            of chosen kernels)               drift, run size,        mapping, row policy,
  real/log_vllm.py              bench/nvbit_amcas/               writes .trace files)    scheduler, timings)
                                                                  real/analyze_nvbit.py   sim/run_one.py
```

- **vLLM** runs the model. Decode steps launch two big kernel types: FlashAttention
  (`flash_fwd_splitkv_kernel`: reads the KV cache) and the fused-MoE GEMMs (`fused_moe_kernel`:
  read expert weights).
- **NVBit** (NVIDIA Binary Instrumentation Tool) rewrites GPU kernels as they load, so that our
  own code runs at chosen instructions. Our tool records warp entry/exit times and the address
  of every global load.
- **Ramulator** replays those addresses against a model of HBM3 and tells us row hits, conflicts,
  bandwidth and latency under a given address mapping and row policy.

Time: about half a day. Disk: a memory capture of attention is ~220 MB, of MoE ~1.3 GB.

---

## 0. Before you start (5 min)

Two shells, one per Python environment:

```bash
# shell A: the GPU side (vLLM, PyTorch)
VPY=~/vllm-env/bin/python
$VPY -c "import vllm, torch; print(vllm.__version__, torch.cuda.is_available())"   # 0.29.0 True

# shell B: the simulator side (Ramulator, pandas)
source ~/ramulator2/ramulator2-venv/bin/activate
python -c "import ramulator; print('ramulator ok')"
```

Checks:

```bash
nvidia-smi --query-compute-apps=pid,process_name --format=csv   # empty = nobody else on the GPU
nvidia-smi --query-gpu=utilization.gpu --format=csv             # ~0 %
df -h .                                                          # want >= 5 GB free
export PATH=/usr/local/cuda/bin:$PATH                            # NVBit needs nvdisasm
```

Why the GPU must be idle: timing captures measure how far apart thread blocks (CTAs) drift. If
another job time-slices the GPU, CTAs show ~2 ms holes (seen in B7; B8 redid it on an idle GPU).

What is where:

| thing | path |
|---|---|
| model (13 GB, bf16) | `~/models/OLMoE-1B-7B-0125-Instruct` |
| prompts | `~/datasets/alpaca/prompts.json` |
| NVBit 1.8.0 (1.8.1 does not work on GB10) | `~/tools/nvbit180/nvbit_release_aarch64` |
| our NVBit tool | `bench/nvbit_amcas/` (`amcas_trace.cu`, builds `nvbit_amcas.so`) |
| old captures (B7/B8) | `data/nvbit/` |
| Ramulator source | `~/ramulator2` (C++ in `src/`, Python wrappers in `python/ramulator/`) |

---

## 1. Run the model and log what it does (20 min)

First just run vLLM, without NVBit. `real/log_vllm.py` serves Alpaca prompts with continuous
batching and records, at every scheduler step, each request's **KV block table** (where its KV
cache lives) and every token's **top-8 experts** per layer.

```bash
# shell A
$VPY real/log_vllm.py --n-prompts 20 --max-num-seqs 8 --out data/real/my_smoke.npz
```

- The first model load takes ~4 min (13 GB from disk), then ~30 s for 20 prompts.
- Watch the `non-default args` line vLLM prints: eager mode, FLASH_ATTN, Triton MoE backend,
  block size 16, a KV pool of 4,096 blocks.
- The last line is a JSON summary: KV cache shape `[4096, 16, 16, 256]` = [blocks][heads]
  [tokens][K 128 | V 128] per layer. This is the real vLLM layout we found in B7.

Read the log:

```bash
# shell B
python real/analyze_log.py data/real/my_smoke.npz
```

Look for: how often consecutive blocks of a sequence are neighbours in memory (almost never:
the free list scatters them) and how even the expert routing is (entropy close to 1 = uniform).
These are the two assumptions our synthetic traces make.

**Try:** `--max-num-seqs 32`, or `--num-blocks 1024` (a small pool forces more reuse). Does the
block placement change?

---

## 2. Capture real kernels with NVBit (1-1.5 h)

### 2a. How NVBit is attached

No change to vLLM or PyTorch. The CUDA driver loads our tool into the process when this variable
is set:

```bash
CUDA_INJECTION64_PATH=bench/nvbit_amcas/nvbit_amcas.so
```

Our tool is controlled by environment variables:

| variable | meaning |
|---|---|
| `AMCAS_FILTER` | comma-separated substrings of kernel names to consider (`flash_fwd_splitkv`, `fused_moe_kernel`) |
| `AMCAS_SKIP` | how many matching launches to let run normally first |
| `AMCAS_COUNT` | how many matching launches to capture after that (0 = only list them) |
| `AMCAS_MODE` | 0 = timing only (warp entry/exit, `%globaltimer`, `%smid`); 1 = also every global load address |
| `AMCAS_OUT` | output file; `<file>.launches` lists every matching launch |

After the capture window the tool ends the process on purpose (NVBit 1.8.0 cannot switch
instrumentation off again; the first attempt without this wrote 100 GB).

The workload, `real/nvbit_vllm.py`, is made deterministic: 16 sequences with ~600-token prompts,
greedy decoding, exactly 32 new tokens each. So the kernel launch order is identical every run
and a launch number found once can be reused.

Optional, to see the tool build (it is already built):

```bash
cd bench/nvbit_amcas && make && cd ../..
```

### 2b. List the launches (5 min)

```bash
# shell A
mkdir -p data/nvbit/mine
CUDA_INJECTION64_PATH=bench/nvbit_amcas/nvbit_amcas.so AMCAS_COUNT=0 AMCAS_OUT=data/nvbit/mine/list.bin \
    $VPY real/nvbit_vllm.py --batch 16 --ctx 600 --gen 32 > data/nvbit/mine/list.log 2>&1
```

`data/nvbit/mine/list.bin.launches` has one line per kernel launch: `matched_idx`, `launch_id`,
`captured`, `grid`, `block`, `name`. Find the attention kernels:

```bash
grep -n flash_fwd_splitkv data/nvbit/mine/list.bin.launches | head
grep -c flash_fwd_splitkv data/nvbit/mine/list.bin.launches     # 608 in B7 = 16 layers x 38 passes
```

Without a filter every launch matches, so here `matched_idx` counts all kernels (11,678 in B7).
With `AMCAS_FILTER=flash_fwd_splitkv` it counts only attention launches, 16 per forward pass
(one per layer). 608 = 16 x 38 passes: vLLM's warm-up / profiling passes and the prefill come
first (grid `8,16,16`), then the 32 decode steps (grid `1,16,16` = 256 CTAs, one per (sequence,
KV head)). B7 skipped 432 attention launches (27 passes) and captured the next ones, which the
B7 notes call **decode step 20**: attention matched launches 432-447 (in B7 the first was launch
id 8492), MoE matched launches 864-895 (2 GEMMs x 16 layers).

### 2c. Timing capture of attention (5-10 min)

```bash
CUDA_INJECTION64_PATH=bench/nvbit_amcas/nvbit_amcas.so AMCAS_FILTER=flash_fwd_splitkv \
    AMCAS_SKIP=432 AMCAS_COUNT=16 AMCAS_MODE=0 AMCAS_OUT=data/nvbit/mine/time_attn.bin \
    timeout 1200 $VPY real/nvbit_vllm.py --batch 16 --ctx 600 --gen 32 > data/nvbit/mine/time_attn.log 2>&1
ls -la data/nvbit/mine/time_attn.bin*                            # ~10 MB
```

### 2d. Memory capture of attention (15-20 min)

Mode 1 records the address of every load of every warp. Instrumented kernels run ~4x slower,
so this capture is for **addresses and per-CTA order**, not timing.

```bash
CUDA_INJECTION64_PATH=bench/nvbit_amcas/nvbit_amcas.so AMCAS_FILTER=flash_fwd_splitkv \
    AMCAS_SKIP=432 AMCAS_COUNT=2 AMCAS_MODE=1 AMCAS_OUT=data/nvbit/mine/mem_attn.bin \
    timeout 1800 $VPY real/nvbit_vllm.py --batch 16 --ctx 600 --gen 32 > data/nvbit/mine/mem_attn.log 2>&1
ls -la data/nvbit/mine/mem_attn.bin*                             # ~220 MB
```

**Try (optional, ~1.3 GB):** the MoE GEMMs: `AMCAS_FILTER=fused_moe_kernel AMCAS_SKIP=864
AMCAS_COUNT=2`. Grid `2176,1,1`: many CTAs hold empty tiles and exit at once.

---

## 3. Look at the captures and make Ramulator traces (15 min)

```bash
# shell B
python real/drift_clean.py mine=data/nvbit/mine/time_attn.bin --out data/nvbit/mine/drift.csv
python real/analyze_nvbit.py data/nvbit/mine/mem_attn.bin --trace-out data/traces/mine --out data/nvbit/mine/stats.csv
ls data/traces/mine/                                             # <capture>_L<launch>.trace (+ .ctas.npz)
head -3 data/traces/mine/mem_attn.bin_L8492.trace                # "LD <address>": one 32 B read per line
```

The launch id in the file name (`L8492` in B7) can differ on your run.

What to read in the output:

| column | meaning | B7 value (attention) |
|---|---|---|
| `ctas`, `first-wave ctas` | thread blocks; how many run at once (one per SM) | 256, 48 |
| `granule B` | bytes a CTA reads contiguously before jumping | **127.7**: the 128 B run our mapping KVX128 is built around |
| `d_dur` / `d` (drift.csv) | spread of CTA speeds (0 = lock step) | ~0.5 for real decode kernels |
| `trace pages (2 MiB)` | footprint after compaction | 46 |

The `.trace` file is the kernel's loads in the captured global order, with repeat reads dropped
(they would hit in L2) and addresses compacted per 2 MiB page.

---

## 4. Run Ramulator by hand (30 min)

One run = one trace x one DRAM x one address mapping x one row policy x a channel count:

```bash
# shell B
T=data/traces/mine/mem_attn.bin_L8492.trace
python sim/run_one.py --trace $T --dram hbm3 --mapper RoBaRaCoCh --policy ClosedCAP4 --channels 1
```

~20 s. The last line is `RESULT {...}`:

| field | meaning |
|---|---|
| `row_hits` / `row_misses` / `row_conflicts` | access to the open row / to a closed bank / to a bank with another row open |
| `hit_rate`, `conflict_rate` | the same as fractions |
| `acc_per_act` | accesses per row activation (higher = better row locality) |
| `bw_MBps` | achieved bandwidth |
| `avg_read_lat_cyc` | mean read latency in memory cycles (0.625 ns at 6400 Mbps) |
| `cycles` | total simulated memory cycles |
| `pol_*` | the row policy's own counters (PredCAP / AdaptiveCAP only) |

**Our mapping (KVX128).** Ramulator's own mappers (RoBaRaCoCh, MOP4CLXOR, ...) run on the trace as
is. Ours are applied by rewriting the trace once, then running it as RoBaRaCoCh:

```bash
R=$(python sim/remap_one.py $T KVX128)                       # prints the remapped copy's path
python sim/run_one.py --trace $R --dram hbm3 --mapper KVX128 --policy PA0 --channels 1
```

Checked: on the B7 attention trace this gives ~25.5 GB/s vs ~8.3 GB/s for RoBaRaCoCh + CAP4.
For 16 channels remap for 16: `sim/remap_one.py $T KVX128 --channels 16`, then `--channels 16`.

**Policies to compare** (`--policy`):

| name | what it is |
|---|---|
| `Open`, `Closed`, `ClosedCAP4`, `ClosedCAP<n>` | keep rows open / close after every access / after n accesses |
| `Adaptive` = `PA0` | A0, our AdaptiveCAP (cap 4 / 8 / 16) |
| `PA1_4_32`, `PA1P_4_32` | A1 with caps 4..32 (P = uses the queue when it already knows the next request) |
| `PA6_4_32`, `PA7_4_32` | loop-count and TAGE-style predictors |
| `Oracle` | look-ahead upper bound (two passes) |

Add `--policy-log close.csv` to a PredCAP run to get one line per row close
(`clk,bank,row,accesses,cap,reason`).

**Try:** the same trace with `Open`, `ClosedCAP4`, `PA0`, `PA1P_4_32`, `Oracle`, at 1 and 16
channels. Which closes the gap to the oracle?

---

## 5. Change Ramulator's settings (1-1.5 h)

Three levels, from quick to deep. Make one change at each level and rerun the same trace.

### 5a. On the command line (no code)

`--dram` (`hbm3`, `lpddr5`, `ddr5`, `ddr4`), `--mapper`, `--policy`, `--channels`. Example:

```bash
python sim/run_one.py --trace $T --dram ddr5 --mapper RoBaRaCoCh --policy ClosedCAP4 --channels 1
```

(A DDR5 trace needs 64 B requests: our generated traces carry `req_bytes` in their `.meta.json`
and `run_one.py` refuses a mismatch. Captured traces have no meta, so this run is allowed.)

### 5b. In `sim/run_one.py` (Python; no rebuild)

Everything Ramulator gets is assembled in `DRAMS` (top of the file) and `_simulate()`:

```python
"hbm3": dict(
    req_bytes=32,
    make_dram=lambda: ramulator.dram.HBM3(org_preset="HBM3_16Gb_8hi", timing_preset="HBM3_6400Mbps"),
    controller=lambda **kw: ramulator.controller.HBM34(**kw),
    refresh=lambda: ramulator.refresh_manager.HBM34PerBankRefresh(),
),
```

| what to change | how |
|---|---|
| a DRAM timing | add it to `HBM3(...)`: `nRCDRD=62, nRP=52` (names and defaults in `~/ramulator2/python/ramulator/dram/hbm3.py`, `timing_presets`) |
| DRAM organisation | `org_preset=` another name from `org_presets` in the same file (`HBM3_32Gb_8hi`, ...), or override a field, e.g. `bank=8` |
| controller queues | `HBM34(read_buffer_size=8, **kw)` (defaults: read/write buffers 32, write watermarks 0.2 / 0.8) |
| scheduler | `ramulator.scheduler.FRFCFS()` in `_simulate()` (first-ready, first-come-first-served) |
| how the frontend feeds requests | `ramulator.frontend.LoadStoreTrace(clock_ratio=...)` in `_simulate()` |

Checked on a small C2 trace: doubling tRCD and tRP takes 44,889 -> 76,393 cycles; a read queue
of 8 instead of 32 adds another 2%.

Undo your edits afterwards: `git checkout sim/run_one.py`.

### 5c. In the C++ (rebuild needed)

The row policies live in `~/ramulator2/src/ramulator/controller/rowpolicy/impl/`:
`closed_cap.cpp` (CAP n), `adaptive_cap.cpp` (A0), `pred_cap.cpp` (A0-A7, Oracle). Each policy
has the hooks `on_arrive` (a request entered the queue), `try_upgrade_command` (turn RD into
RDA = read + close), `on_issue` (a command went to DRAM), `pre_schedule` (inject a precharge).

A small experiment: in `pred_cap.cpp`, A1 predicts "keep open" when its 2-bit counter is >= 2.
Make it stricter (>= 3) in `predict()` (`bool base = m_p[k(bank, b)] >= 2;`), rebuild, rerun
`PA1_4_32`, then restore:

```bash
cp ~/ramulator2/src/ramulator/controller/rowpolicy/impl/pred_cap.cpp /tmp/pred_cap.keep   # back up first
# ... edit ...
cd ~/ramulator2 && ./build.sh && cd ~/Documents/AMCAS_Project
python sim/run_one.py --trace $R --dram hbm3 --mapper KVX128 --policy PA1_4_32 --channels 1
cp /tmp/pred_cap.keep ~/ramulator2/src/ramulator/controller/rowpolicy/impl/pred_cap.cpp && (cd ~/ramulator2 && ./build.sh)
python sim/verify_predcap.py                                     # must say VERIFY PASS again
```

- A build takes a few minutes. Python sees the new library at the next run.
- If you add or rename a parameter (`RAMULATOR_PARSE_PARAM`), also run
  `python -m ramulator codegen` in `~/ramulator2` so the Python wrapper knows it.
- DRAM timing *rules* (which command waits for which) are in `~/ramulator2/python/ramulator/dram/hbm3.py`
  (`timing_constraints`); the controller itself is `src/ramulator/controller/impl/hbm_controller_base.cpp`.
- The committed copy of our policy code is `ramulator_patches/ramulator2/pred_cap.cpp`.

---

## 6. When something goes wrong

| symptom | cause / fix |
|---|---|
| `CUDA_ERROR_INVALID_SOURCE` when the tool loads | NVBit 1.8.1; the Makefile must point at `~/tools/nvbit180` |
| tool fails on `nvdisasm` | `export PATH=/usr/local/cuda/bin:$PATH` |
| capture file stays empty | the filter or skip never matched: do the listing run (2b) and check names / counts |
| the process ends right after the capture | expected (the tool exits after the window) |
| CTA durations with ~2 ms holes | the GPU was shared; check `nvidia-smi` and repeat |
| vLLM out of memory | lower `--gpu-mem` (log_vllm) or `--num-blocks` |
| `run_one.py` refuses a trace | it was remapped for another mapper / channel count, or made for another DRAM request size |
| disk full | mode-1 MoE captures are ~1.3 GB; delete `data/nvbit/mine/*.bin` when done |

## 7. Checklist

- [ ] 1: vLLM run logged and analysed (block placement, routing)
- [ ] 2b: launch list; found attention launches of decode step 20
- [ ] 2c / 2d: timing and memory captures of attention
- [ ] 3: drift and run size read; a `.trace` written
- [ ] 4: the trace on RoBaRaCoCh vs KVX128, and 4-5 policies incl. Oracle
- [ ] 5a / 5b / 5c: one change at each level, with the effect noted, and everything restored
