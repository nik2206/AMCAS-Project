#!/usr/bin/env python3
"""Memory-trace generator for the LLM DRAM row-buffer study.

Writes Ramulator2 LoadStoreTrace files: one request per line, "LD <addr>" or
"ST <addr>". Patterns work in 64 B lines (what the GPU's L2 asks for); each
line is then split into --req-bytes DRAM requests, which must match the DRAM's
transaction size (32 B for HBM3, 64 B for DDR4). Each trace also gets a sidecar
<trace>.meta.json recording the exact parameters, so every result can be
traced back to how its input was made.

Patterns:
  seq      consecutive 64 B lines starting at a random aligned base (A0)
  rand     uniformly random 64 B lines within the footprint (A0)
  chunked  read one --chunk-byte aligned chunk start to end, then jump to a
           uniformly random chunk (A1)
  kv       paged KV-cache reads of a decode step, one or more sequences (A2, A3)
  moe      concurrent expert-weight streams chosen by top-k routing (A4)
  mixed    one MoE decode layer per step: attention weights, KV, experts (A5)

New patterns are added by writing a function that returns a numpy array of
addresses, registering it in PATTERNS and listing its arguments in PATTERN_ARGS.

Example:
  python gen_trace.py --pattern rand --n 1000000 --seed 0 --out ../data/traces/a0/rand_s0.trace
"""
import argparse
import json
import os
import sys

import numpy as np

import real_log

LINE = 64  # bytes per logical access (one cache line)


def pattern_seq(rng, n, footprint, **_):
    """Consecutive lines; the start offset is the only randomness."""
    n_lines = footprint // LINE
    start = int(rng.integers(0, n_lines))
    return ((start + np.arange(n, dtype=np.int64)) % n_lines) * LINE


def pattern_rand(rng, n, footprint, **_):
    """Uniformly random lines over the footprint."""
    return rng.integers(0, footprint // LINE, size=n, dtype=np.int64) * LINE


def pattern_chunked(rng, n, footprint, chunk, **_):
    """Whole chunk-aligned chunks of `chunk` bytes, each at a random chunk slot."""
    if chunk % LINE or footprint % chunk:
        raise SystemExit(f"chunk must be a multiple of {LINE} B and divide the footprint")
    per = chunk // LINE
    n_chunks = -(-n // per)
    starts = rng.integers(0, footprint // chunk, size=n_chunks, dtype=np.int64) * chunk
    return (starts[:, None] + np.arange(per, dtype=np.int64) * LINE).ravel()[:n]


def interleave(streams, gran, jitter=None):
    """Round-robin merge of address streams, `gran` bytes from each in turn.

    Stands in for many CTAs reading concurrently; exhausted streams drop out.
    jitter = (rng, skew_bytes, drift) takes the streams out of lock step, as
    real CTAs drift: each stream starts after a random delay of up to
    skew_bytes of its own reads and runs at a random speed in
    [1 - drift, 1 + drift]. Turns are then merged by their start time.
    """
    g = max(1, gran // LINE)
    pos = [np.arange(len(s)) for s in streams]
    time = [p // g for p in pos]
    if jitter is not None and (jitter[1] or jitter[2]):
        rng, skew, drift = jitter
        delay = rng.uniform(0, skew / (g * LINE), len(streams))
        speed = rng.uniform(1 - drift, 1 + drift, len(streams))
        time = [d + t / s for d, t, s in zip(delay, time, speed)]
    order = np.lexsort((np.concatenate(pos),
                        np.concatenate([np.full(len(s), i) for i, s in enumerate(streams)]),
                        np.concatenate(time)))
    return np.concatenate(streams)[order]


def repeat_to(steps_fn, n):
    """Call steps_fn() (one step's addresses) until n lines are collected."""
    out, total = [], 0
    while total < n:
        a = steps_fn()
        out.append(a)
        total += len(a)
    return np.concatenate(out)[:n]


# --- Paged KV cache (A2, A3) ------------------------------------------------
# vLLM-style per-layer cache: a K region and a V region, each an array of
# blocks [block_size, kv_heads, head_dim] in fp16. Layers sit side by side in
# the footprint and share one block table, as in vLLM.

def block_table(rng, n, pool, alloc, frag_run):
    """Physical block ids for n logical blocks out of a pool of `pool` blocks."""
    if n > pool:
        raise SystemExit(f"need {n} KV blocks but the pool only has {pool}")
    if alloc == "contiguous":
        return int(rng.integers(0, pool - n + 1)) + np.arange(n)
    if alloc == "scattered":
        return rng.choice(pool, n, replace=False)
    if alloc == "fragmented":  # random extents of frag_run consecutive blocks
        ext = rng.choice(pool // frag_run, -(-n // frag_run), replace=False)
        return (ext[:, None] * frag_run + np.arange(frag_run)).ravel()[:n]
    raise SystemExit(f"unknown alloc {alloc}")


def kv_seq_lines(table, k_base, v_base, block_bytes, order, block_size, kv_heads, head_bytes):
    """Lines one sequence reads for one layer: per block, its K part then its V part."""
    blk = table[:, None] * block_bytes
    if order == "whole":
        offs = [np.arange(block_bytes // LINE) * LINE]
    elif order == "per_head":  # one head's 256 B slice of every token, head by head
        token_bytes = kv_heads * head_bytes
        offs = [(np.arange(block_size)[:, None] * token_bytes + h * head_bytes
                 + np.arange(head_bytes // LINE) * LINE).ravel() for h in range(kv_heads)]
    else:
        raise SystemExit(f"unknown order {order}")
    return np.concatenate([np.stack([k_base + blk + o, v_base + blk + o], axis=1).ravel() for o in offs])


def real_cursor(rng, real_log_path, pool):
    """Iterator over real decode steps (tables, topk), checking the block pool fits."""
    log = real_log.load(real_log_path)
    if pool is not None and log.max_block >= pool:
        raise SystemExit(f"real log uses block {log.max_block} but the pool only has {pool}")
    return log.cursor(rng)


def vllm_streams(table, base, block_size, kv_heads, head_bytes, order):
    """vLLM's real KV layout (B7c, seen on vLLM 0.29 / FLASH_ATTN on the GB10):
    one contiguous block of [kv_heads][block_size][K|V of head_dim] per layer,
    i.e. head-major with K and V side by side. order=whole: one stream per
    sequence reading its blocks in full; per_head: one stream per (sequence,
    KV head), each reading its head's block_size*2*head_bytes slice of every
    block (FlashAttention's decode grid is (sequence, KV head))."""
    hb = block_size * 2 * head_bytes
    bb = kv_heads * hb
    blk = base + table[:, None] * bb
    if order == "whole":
        return [(blk + np.arange(bb // LINE) * LINE).ravel()]
    return [(blk + h * hb + np.arange(hb // LINE) * LINE).ravel() for h in range(kv_heads)]


def pattern_kv(rng, n, footprint, block_size, alloc, order, seq_len, batch, layers,
               kv_heads, head_dim, frag_run, interleave_bytes, jitter, real_log=None, kv_layout="split", **_):
    """Decode-step KV reads for `batch` sequences of `seq_len` tokens, layer by layer.

    With real_log, block tables (and context lengths) come from a vLLM log, one
    real decode step per generated step; seq_len and alloc are then unused."""
    head_bytes = head_dim * 2
    block_bytes = block_size * kv_heads * head_bytes
    layer_bytes = footprint // layers
    pool = (layer_bytes // 2) // block_bytes
    if real_log:
        cur = real_cursor(rng, real_log, pool)
    else:
        nb = -(-seq_len // block_size)
        fixed = block_table(rng, nb * batch, pool, alloc, frag_run).reshape(batch, nb)

    def step():
        tables = next(cur)[0][:batch] if real_log else fixed
        out = []
        for l in range(layers):
            if kv_layout == "vllm":
                seqs = [st for t in tables for st in
                        vllm_streams(t, l * layer_bytes, block_size, kv_heads, head_bytes, order)]
                out.append(seqs[0] if len(seqs) == 1 else interleave(seqs, interleave_bytes, jitter))
                continue
            k_base, v_base = l * layer_bytes, l * layer_bytes + layer_bytes // 2
            seqs = [kv_seq_lines(t, k_base, v_base, block_bytes, order, block_size, kv_heads, head_bytes)
                    for t in tables]
            out.append(seqs[0] if len(seqs) == 1 else interleave(seqs, interleave_bytes, jitter))
        return np.concatenate(out)

    return repeat_to(step, n)


# --- MoE expert fetch (A4) --------------------------------------------------
# Each expert's weights are one contiguous region of expert_bytes, packed back
# to back (by default footprint / experts, so each is aligned to its own
# power-of-two size; real expert sizes are not powers of two). Every step,
# `tokens` tokens each pick top_k distinct experts; the active experts'
# weights are then streamed concurrently.

def pattern_moe(rng, n, footprint, experts, top_k, tokens, routing, zipf_s, expert_bytes, interleave_bytes,
                jitter, real_log=None, **_):
    if experts * expert_bytes > footprint:
        raise SystemExit("moe: experts x expert_bytes does not fit in the footprint")
    if real_log:  # real top-k of the first `tokens` tokens of each decode step, layers in turn
        cur, layer = real_cursor(rng, real_log, None), [0]

        def real_picks():
            topk = next(cur)[1]
            l = layer[0] % topk.shape[1]
            layer[0] += 1
            return topk[:tokens, l, :].ravel().astype(np.int64)
    if real_log:
        prob = None
    elif routing == "uniform":
        prob = np.full(experts, 1.0 / experts)
    elif routing == "zipf":  # popularity order is a random permutation of experts
        w = 1.0 / np.arange(1, experts + 1) ** zipf_s
        prob = (w / w.sum())[rng.permutation(experts)]
    else:
        raise SystemExit(f"unknown routing {routing}")

    def step():
        picks = real_picks() if real_log else \
            np.concatenate([rng.choice(experts, top_k, replace=False, p=prob) for _ in range(tokens)])
        active = np.unique(picks)
        lines = np.arange(expert_bytes // LINE) * LINE
        return interleave([e * expert_bytes + lines for e in active], interleave_bytes, jitter)

    return repeat_to(step, n)


# --- Mixed decode step (A5) ---------------------------------------------------
# One MoE transformer layer per step: attention weights (read by
# weight_streams CTAs, one contiguous panel each), then the batch's KV reads,
# then the active experts. Footprint layout: [attention weights | KV region |
# experts]. `serial` runs the three phases one after another (separate
# kernels); `overlap` streams all of them at once (e.g. two-micro-batch overlap).

def pattern_mixed(rng, n, footprint, batch, seq_len, block_size, kv_heads, head_dim, attn_bytes,
                  weight_streams, experts, top_k, expert_bytes, kv_region_bytes, mode, interleave_bytes, jitter,
                  real_log=None, kv_layout="split", order="whole", **_):
    """order (split layout only; C4c / Stage C): how each sequence's KV is read. whole = block
    by block; per_head = one head's slice of every token, head by head (the split per-head
    layout); mixed = even sequences whole, odd sequences per head."""
    head_bytes = head_dim * 2
    block_bytes = block_size * kv_heads * head_bytes
    kv_base = attn_bytes
    ex_base = kv_base + kv_region_bytes
    if ex_base + experts * expert_bytes > footprint:
        raise SystemExit("mixed: attention + KV region + experts do not fit in the footprint")
    pool = (kv_region_bytes // 2) // block_bytes
    nb = -(-seq_len // block_size)
    if real_log:  # real block tables and the same step's routing (layers in turn)
        cur, layer = real_cursor(rng, real_log, pool), [0]
    else:
        fixed = block_table(rng, nb * batch, pool, "scattered", 1).reshape(batch, nb)
    panel = attn_bytes // weight_streams
    lines = lambda nbytes: np.arange(nbytes // LINE, dtype=np.int64) * LINE

    def step():
        weights = [w * panel + lines(panel) for w in range(weight_streams)]
        if real_log:
            tables, topk = next(cur)
            tables = tables[:batch]
            l = layer[0] % topk.shape[1]
            layer[0] += 1
            picks = topk[:batch, l, :].ravel().astype(np.int64)
        else:
            tables = fixed
            picks = np.concatenate([rng.choice(experts, top_k, replace=False) for _ in range(batch)])
        if kv_layout == "vllm":  # one stream per (sequence, KV head), as FlashAttention reads it
            kv = [st for t in tables for st in vllm_streams(t, kv_base, block_size, kv_heads, head_bytes, "per_head")]
        else:
            orders = [order if order != "mixed" else ("whole", "per_head")[i % 2] for i in range(len(tables))]
            kv = [kv_seq_lines(t, kv_base, kv_base + kv_region_bytes // 2, block_bytes, o,
                               block_size, kv_heads, head_bytes) for t, o in zip(tables, orders)]
        moe = [ex_base + e * expert_bytes + lines(expert_bytes) for e in np.unique(picks)]
        if mode == "serial":
            return np.concatenate([interleave(s, interleave_bytes, jitter) for s in (weights, kv, moe)])
        if mode == "overlap":
            return interleave(weights + kv + moe, interleave_bytes, jitter)
        raise SystemExit(f"unknown mode {mode}")

    return repeat_to(step, n)


# --- Captured real order (B7b) -------------------------------------------------
# A real address stream (one "LD <addr>" per line, e.g. the 32 B sectors that
# real/analyze_nvbit.py extracts from an NVBit capture of a vLLM kernel, in
# first-touch order). Kept as 64 B lines in first-touch order, then repeated to n.

def pattern_file(rng, n, footprint, file, **_):
    with open(file) as f:
        a = np.fromiter((int(l.split()[1]) for l in f if l.strip()), dtype=np.int64)
    a = a // LINE * LINE
    _, first = np.unique(a, return_index=True)
    a = a[np.sort(first)]
    if a.max() >= footprint:
        raise SystemExit(f"file: addresses reach {a.max():#x}, beyond the footprint {footprint:#x}")
    return np.resize(a, n) if n else a


def pattern_ctas(rng, n, footprint, file, resident, interleave_bytes, jitter, **_):
    """Real per-CTA address streams (B7b: <capture>.ctas.npz from real/analyze_nvbit.py,
    CTAs in start order) replayed with modelled timing: waves of `resident`
    concurrent CTAs (one per SM slot), each wave interleaved like any other
    concurrent streams (lock step, or --drift / --skew-bytes). Repeat reads of a
    line are dropped (L2 hits); DRAM sees each line's first touch."""
    z = np.load(file)
    cut = np.cumsum(z["lens"])[:-1]
    ctas = [c // LINE * LINE for c in np.split(z["addrs"], cut)]
    ctas = [c[np.sort(np.unique(c, return_index=True)[1])] for c in ctas]
    if max(int(c.max()) for c in ctas) >= footprint:
        raise SystemExit("ctas: addresses beyond the footprint")
    out = [interleave(ctas[i:i + resident], interleave_bytes, jitter) for i in range(0, len(ctas), resident)]
    a = np.concatenate(out)
    # lines read again (e.g. token activations every N-tile CTA reads) hit in L2:
    # keep each line's first touch only, as DRAM sees it
    a = a[np.sort(np.unique(a, return_index=True)[1])]
    return np.resize(a, n) if n else a


PATTERNS = {
    "seq": pattern_seq,
    "rand": pattern_rand,
    "chunked": pattern_chunked,
    "kv": pattern_kv,
    "moe": pattern_moe,
    "mixed": pattern_mixed,
    "file": pattern_file,
    "ctas": pattern_ctas,
}

# Pattern-specific arguments recorded in the .meta.json sidecar.
PATTERN_ARGS = {
    "file": ["file"],
    "ctas": ["file", "resident", "interleave_bytes", "skew_bytes", "drift"],
    "seq": [],
    "rand": [],
    "chunked": ["chunk"],
    "kv": ["block_size", "alloc", "order", "seq_len", "batch", "layers", "kv_heads", "head_dim",
           "frag_run", "interleave_bytes", "skew_bytes", "drift", "real_log", "kv_layout"],
    "moe": ["experts", "top_k", "tokens", "routing", "zipf_s", "expert_bytes", "interleave_bytes",
            "skew_bytes", "drift", "real_log"],
    "mixed": ["batch", "seq_len", "block_size", "kv_heads", "head_dim", "attn_bytes", "weight_streams",
              "experts", "top_k", "expert_bytes", "kv_region_bytes", "mode", "interleave_bytes",
              "skew_bytes", "drift", "real_log", "kv_layout", "order"],
}


def parse_size(s):
    """Parse sizes like 4096, 64K, 256M, 1G (powers of two)."""
    s = str(s).strip().upper().rstrip("B")
    mult = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
    if s and s[-1] in mult:
        return int(float(s[:-1]) * mult[s[-1]])
    return int(s)


def split_lines(addrs, is_write, req_bytes):
    """Expand each 64 B line into LINE/req_bytes consecutive DRAM requests."""
    k = LINE // req_bytes
    offs = np.arange(k, dtype=np.int64) * req_bytes
    return (addrs[:, None] + offs).ravel(), np.repeat(is_write, k)


def write_trace(path, addrs, is_write):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ops = np.where(is_write, "ST", "LD")
    with open(path, "w") as f:
        # Writing in blocks keeps memory flat for multi-million-line traces.
        for i in range(0, len(addrs), 1 << 18):
            a = addrs[i:i + (1 << 18)]
            o = ops[i:i + (1 << 18)]
            f.write("".join(f"{op} {int(x)}\n" for op, x in zip(o, a)))


def summarize(addrs):
    """Quick statistics used to sanity-check a trace."""
    d = np.diff(addrs)
    breaks = np.count_nonzero(d != LINE)
    return {
        "requests": int(len(addrs)),
        "unique_lines": int(len(np.unique(addrs))),
        "span_bytes": int(addrs.max() - addrs.min() + LINE),
        # Average number of consecutive lines before a jump.
        "avg_run_lines": float(len(addrs) / (breaks + 1)),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pattern", required=True, choices=sorted(PATTERNS))
    p.add_argument("--n", type=int, default=1_000_000, help="number of 64 B line accesses")
    p.add_argument("--footprint", default="256M", help="address range touched (e.g. 256M)")
    p.add_argument("--chunk", default="4K", help="chunk size for the chunked pattern (e.g. 256, 4K)")
    kv = p.add_argument_group("kv pattern (defaults: Llama-3-8B-like KV shapes)")
    kv.add_argument("--block-size", type=int, default=16, help="tokens per KV block")
    kv.add_argument("--alloc", default="scattered", choices=["contiguous", "scattered", "fragmented"])
    kv.add_argument("--order", default="whole", choices=["whole", "per_head", "mixed"],
                    help="mixed: mixed pattern only, even sequences whole, odd per head")
    kv.add_argument("--seq-len", type=int, default=4096, help="tokens per sequence")
    kv.add_argument("--batch", type=int, default=1, help="sequences decoded together")
    kv.add_argument("--layers", type=int, default=4, help="layers sharing the footprint")
    kv.add_argument("--kv-heads", type=int, default=8)
    kv.add_argument("--head-dim", type=int, default=128)
    kv.add_argument("--frag-run", type=int, default=4, help="blocks per extent for alloc=fragmented")
    moe = p.add_argument_group("moe pattern")
    moe.add_argument("--experts", type=int, default=8)
    moe.add_argument("--top-k", type=int, default=2)
    moe.add_argument("--tokens", type=int, default=1, help="tokens routed per step")
    moe.add_argument("--routing", default="uniform", choices=["uniform", "zipf"])
    moe.add_argument("--zipf-s", type=float, default=1.2)
    moe.add_argument("--expert-bytes", default=None,
                     help="bytes per expert (default: footprint / experts for moe, 384K for mixed)")
    mix = p.add_argument_group("mixed pattern (also uses the kv and moe shape flags)")
    mix.add_argument("--attn-bytes", default="1M", help="attention weight bytes per layer")
    mix.add_argument("--weight-streams", type=int, default=8, help="CTAs reading the attention weights")
    mix.add_argument("--kv-region-bytes", default="128M", help="KV cache region (K + V)")
    mix.add_argument("--mode", default="serial", choices=["serial", "overlap"])
    p.add_argument("--interleave-bytes", default="1K",
                   help="round-robin granularity between concurrent streams (kv batch>1, moe)")
    jit = p.add_argument_group("jitter between concurrent streams (kv batch>1, moe, mixed); 0 = strict lock step")
    jit.add_argument("--skew-bytes", default="0", help="each stream starts after a random delay of up to this many bytes")
    jit.add_argument("--drift", type=float, default=0.0, help="each stream's speed is random in [1-drift, 1+drift]")
    p.add_argument("--file", default=None, help="file / ctas pattern: address stream / per-CTA streams to replay")
    p.add_argument("--resident", type=int, default=48, help="ctas pattern: CTAs running at once")
    p.add_argument("--kv-layout", default="split", choices=["split", "vllm"],
                   help="KV cache layout: split K / V regions (default) or vLLM's real head-major K|V blocks")
    p.add_argument("--real-log", default=None,
                   help="vLLM log (real/log_vllm.py): real block tables (kv, mixed) and routing (moe, mixed)")
    p.add_argument("--write-frac", type=float, default=0.0, help="fraction of requests that are stores")
    p.add_argument("--req-bytes", type=int, default=32, choices=[32, 64],
                   help="DRAM request size: 32 for HBM3, 64 for DDR4")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    footprint = parse_size(args.footprint)
    if args.expert_bytes is None:
        args.expert_bytes = footprint // args.experts if args.pattern == "moe" else "384K"
    if not 0 <= args.drift < 1:
        raise SystemExit("--drift must be in [0, 1)")
    rng = np.random.default_rng(args.seed)
    kw = dict(vars(args), **{k: parse_size(getattr(args, k)) for k in
                             ("chunk", "interleave_bytes", "attn_bytes", "expert_bytes", "kv_region_bytes",
                              "skew_bytes")})
    # Jitter has its own generator, so a jittered trace reads the same blocks
    # and experts as the unjittered one with the same seed; only the timing differs.
    kw["jitter"] = (np.random.default_rng([args.seed, 1]), kw["skew_bytes"], kw["drift"])
    for k in ("n", "footprint", "seed", "out", "pattern"):
        kw.pop(k)
    addrs = PATTERNS[args.pattern](rng, args.n, footprint, **kw)
    is_write = rng.random(len(addrs)) < args.write_frac

    write_trace(args.out, *split_lines(addrs, is_write, args.req_bytes))
    meta = {
        "pattern": args.pattern,
        "n": args.n,
        "footprint": footprint,
        "args": {k: v for k, v in kw.items() if k in PATTERN_ARGS[args.pattern]},
        "write_frac": args.write_frac,
        "req_bytes": args.req_bytes,
        "seed": args.seed,
        "stats": summarize(addrs),
    }
    with open(args.out + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {args.out}: {meta['stats']}", file=sys.stderr)


if __name__ == "__main__":
    main()
