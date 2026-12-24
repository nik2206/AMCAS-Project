#!/usr/bin/env python3
"""Offline address-mapper and row-buffer model (numpy, no Ramulator).

Re-implements Ramulator2's mappers bit for bit (src/ramulator/controller/
addr_mapper/impl/*.cpp at c6c7a5d) for one HBM3_16Gb_8hi channel, so that we
can decode addresses, count per-bank traffic and draw heatmaps without running
the simulator, and later prototype new mappings (B1).

The row-buffer model is in-order with one open row per bank (open page):
the first access to a bank is a miss, the same row as the bank's open row is
a hit, any other row is a conflict. Ramulator's FRFCFS reorders requests, so
its hit rates are somewhat higher; use this model for per-bank structure and
trends, and Ramulator for the reported numbers.

  python dram_model.py --decode 0 32 64 96 128 --mapper MOP4CLXOR
  python dram_model.py --trace ../data/traces/a1/c4K_s0_r32.trace --mapper RoBaRaCoCh
"""
import argparse
import json
import os

import numpy as np

# HBM3_16Gb_8hi, one channel. Mapped levels in Ramulator's level order
# (channel excluded); column is counted after the BL8 prefetch.
LEVELS = ["pc", "sid", "bg", "ba", "row", "col"]
BITS = {"pc": 1, "sid": 1, "bg": 2, "ba": 2, "row": 14, "col": 5}
TX_BYTES = 32
ROW_BYTES = TX_BYTES << BITS["col"]  # 1 KB per bank row
N_BANKS = 1 << (BITS["pc"] + BITS["sid"] + BITS["bg"] + BITS["ba"])  # 64


def _take(a, n):
    """Return (low n bits, remaining bits), like Ramulator's slice_lower_bits."""
    return a & ((1 << n) - 1), a >> n


def map_robaracoch(a):
    out = {}
    out["col"], a = _take(a, BITS["col"])
    for lv in ["pc", "sid", "bg", "ba", "row"]:
        out[lv], a = _take(a, BITS[lv])
    return out


def map_chrabaroco(a):
    out = {}
    for lv in reversed(LEVELS):
        out[lv], a = _take(a, BITS[lv])
    return out


def map_mop4clxor(a):
    out = {}
    col, a = _take(a, 2)
    for lv in ["pc", "sid", "bg", "ba"]:
        out[lv], a = _take(a, BITS[lv])
    hi, a = _take(a, BITS["col"] - 2)
    out["col"] = col + (hi << 2)
    out["row"] = a  # whatever remains
    # Column bits are XOR-ed into the bank-side levels, low bits first.
    shift = 0
    for lv in ["pc", "sid", "bg", "ba"]:
        out[lv] = out[lv] ^ ((out["col"] >> shift) & ((1 << BITS[lv]) - 1))
        shift += BITS[lv]
    return out


def fold_row(row, nbits=6):
    """XOR-fold the row index into nbits (a cheap hash of everything above the row-set)."""
    h = np.zeros_like(row)
    for s in range(0, BITS["row"], nbits):
        h ^= (row >> s) & ((1 << nbits) - 1)
    return h


def _hash_columns(bg_cycle):
    """One 6-bit pattern per row bit, bit order (LSB->MSB) bg0 bg1 ba0 ba1 sid pc.

    Patterns are distinct and of odd weight, so a difference in 1, 2 or 3 row
    bits can never cancel (always a different bank). Row bit i takes its BG part
    from bg_cycle[i % len(bg_cycle)]; within a BG value: lowest weight, then
    lowest value first.
    """
    pools = {}
    for bgv in set(bg_cycle):
        cands = [v for v in range(64) if v & 3 == bgv and bin(v).count("1") % 2 == 1]
        pools[bgv] = sorted(cands, key=lambda v: (bin(v).count("1"), v))
    cols = [pools[bg_cycle[i % len(bg_cycle)]].pop(0) for i in range(BITS["row"])]
    assert len(set(cols)) == len(cols)
    return cols


# v3 (rule fixed before any v3 run): BG part cycles 01 -> 10 -> 11, so every row
# bit moves BG and BG values are balanced (26 of 91 row-bit pairs leave BG
# unchanged; v1 34, v2 42).
V3_COLS = _hash_columns((1, 2, 3))
# v4 (added after the offline dev-set check on seeds 0-5, before any v3/v4
# Ramulator run): BG part alternates 10 -> 11, so every row bit flips bg1. One
# 1 KB turn of a stream (KVX128 or MOP4CLXOR) already spans pc/sid/bg0, and a
# 256 B turn spans pc, so any odd number of differing row bits now moves two
# concurrent streams apart in a bit their turn does not cover.
V4_COLS = _hash_columns((2, 3))


def _balanced_sbox(rng, n_in=7, n_out=6):
    """A random 2^n_in -> n_out-bit table in which every output value appears
    equally often (balanced), so the hash spreads rows evenly over the banks."""
    reps = 1 << (n_in - n_out)
    return rng.permutation(np.repeat(np.arange(1 << n_out, dtype=np.int64), reps))


# v5 (B4g, the "N" mappers): a non-linear hash. Rule fixed a priori, tables drawn
# once from a fixed seed and never re-drawn or tuned. Row = hi7:lo7;
#   h = S0[lo] ^ S1[hi ^ lo]
# Any linear XOR hash satisfies h(x) ^ h(y) = h(x ^ y): two lock-step streams whose
# rows keep the same XOR difference (aligned blocks / experts advancing together)
# collide on *every* row if they collide once. With S-boxes the collision depends
# on the rows themselves, so it lasts ~1/16 of the rows instead of the whole
# stream. Hardware: two 128 x 6-bit ROMs (1.5 kbit) and 13 XOR gates. The row is
# unchanged, so XOR-ing any function of it into the bank bits stays a bijection.
_V5_RNG = np.random.default_rng(20261121)
V5_S0 = _balanced_sbox(_V5_RNG)
V5_S1 = _balanced_sbox(_V5_RNG)


def row_hash(row, version=1):
    """Bits XOR-ed into (bg, ba, sid, pc) by the row hash.

    v1 (B1/B2): a 6-bit fold of the row feeds BG/BA/SID/PC with fold bits
      0-1 / 2-3 / 4 / 5. Flaws: BG only sees row bits {0,1,6,7,12,13}, and row
      bits i and i+6 get the same pattern, so streams whose rows differ in such
      a pair land in the same bank (10 of 91 pairs).
    v2 (B4b, the "F" mappers): BG gets a 2-bit fold of the whole row instead,
      so every row bit moves BG; BA/SID/PC keep the v1 bits. (XOR-ing both folds
      into BG would cancel bits 0,6,12 / 1,7,13.) Keeps the 10 cancelling pairs.
    v3 (B4b2, the "H" mappers): a distinct odd-weight pattern per row bit (see
      _hash_columns), so no 1-, 2- or 3-bit row difference cancels.
    v4 (B4b2, the "J" mappers): as v3, but every pattern sets bg1.
    v5 (B4g, the "N" mappers): non-linear, two balanced 7 -> 6-bit S-boxes
      (see V5_S0 / V5_S1). Same bit order bg0 bg1 ba0 ba1 sid pc.
    """
    if version == 5:
        lo, hi = row & 0x7F, (row >> 7) & 0x7F
        h = V5_S0[lo] ^ V5_S1[hi ^ lo]
        return h & 3, (h >> 2) & 3, (h >> 4) & 1, (h >> 5) & 1
    if version in (3, 4):
        h = np.zeros_like(row)
        for i, c in enumerate(V3_COLS if version == 3 else V4_COLS):
            h ^= ((row >> i) & 1) * c
        return h & 3, (h >> 2) & 3, (h >> 4) & 1, (h >> 5) & 1
    h = fold_row(row)
    bg = fold_row(row, 2) if version == 2 else h & 3
    return bg, (h >> 2) & 3, (h >> 4) & 1, (h >> 5) & 1


def apply_row_hash(out, version=1):
    """XOR the row hash into the bank-side fields of a decoded address (in place).
    The row field is not changed, so the mapping stays a bijection."""
    bg, ba, sid, pc = row_hash(out["row"], version)
    out["bg"] = out["bg"] ^ bg
    out["ba"] = out["ba"] ^ ba
    out["sid"] = out["sid"] ^ sid
    out["pc"] = out["pc"] ^ pc
    return out


def make_kv_mapper(run_cols, xor_in_set, xor_row, version=1):
    """Proposed family (B1). LSB -> MSB:  Col[run] · PC · SID · BG · Col[rest] · BA · Row.

    run_cols consecutive 32 B columns (the run) stay in one bank row; consecutive
    runs rotate over PC -> SID -> BG (16 bank-group units), so a granule keeps its
    row locality while neighbouring granules go to different bank groups (R2).
    xor_in_set: the column bits above the run are XOR-ed into BG and the bank
      bits into PC/SID, so strided reads (e.g. per-head, 2 KB stride) also rotate
      over bank groups (the useful part of MOP4CLXOR, applied above the run).
    xor_row: a fold of the row bits is XOR-ed into BG, BA, SID, PC (in that
      order, so the bits that differ most between neighbouring blocks/experts
      move the bank group first). Streams at the same offset in different
      blocks/experts (lock-step, R1) then land in different bank groups.
    version: which row hash (1-5; see row_hash).
    Every XOR uses fields that are not themselves changed by it, so the mapping
    stays a bijection.
    """
    run_bits = int(np.log2(run_cols))

    def f(a):
        out = {}
        lo, a = _take(a, run_bits)
        for lv in ["pc", "sid", "bg"]:
            out[lv], a = _take(a, BITS[lv])
        hi, a = _take(a, BITS["col"] - run_bits)
        out["ba"], a = _take(a, BITS["ba"])
        out["row"], a = _take(a, BITS["row"])
        out["col"] = lo | (hi << run_bits)
        ba_raw = out["ba"]
        if xor_in_set:
            out["bg"] = out["bg"] ^ (hi & 3) ^ (hi >> 2)
            out["pc"] = out["pc"] ^ (ba_raw & 1)
            out["sid"] = out["sid"] ^ (ba_raw >> 1)
        if xor_row:
            apply_row_hash(out, version)
        return out

    return f


MAPPERS = {
    "RoBaRaCoCh": map_robaracoch,
    "ChRaBaRoCo": map_chrabaroco,
    "MOP4CLXOR": map_mop4clxor,
}
BASELINES = list(MAPPERS)

def with_row_hash(base, version=1):
    """Baseline mapper + the same row hash XOR-ed into BG/BA/SID/PC as KVX:
    classic permutation-based interleaving (Zhang et al., MICRO 2000). This is
    the control that shows what the row hash alone buys on a baseline layout."""
    def f(a):
        return apply_row_hash(base(a), version)
    return f


MAPPERS["RoBaRaCoChX"] = with_row_hash(map_robaracoch)
MAPPERS["MOP4CLXORX"] = with_row_hash(map_mop4clxor)
MAPPERS["MOP4CLXORXF"] = with_row_hash(map_mop4clxor, version=2)  # B4b: v2 hash
MAPPERS["MOP4CLXORXH"] = with_row_hash(map_mop4clxor, version=3)  # B4b2: v3 hash
MAPPERS["MOP4CLXORXJ"] = with_row_hash(map_mop4clxor, version=4)  # B4b2: v4 hash
MAPPERS["MOP4CLXORXN"] = with_row_hash(map_mop4clxor, version=5)  # B4g: v5 non-linear hash

# Candidates, per run size r in bytes: KV<r> layout only, KVC<r> + in-row-set
# XOR (R2 for strided reads), KVX<r> + row hash on top (R1).
for _cols in [4, 8, 16, 32]:  # 32 (KVX1024, whole row per visit) added in B4h
    _r = _cols * TX_BYTES
    MAPPERS[f"KV{_r}"] = make_kv_mapper(_cols, xor_in_set=False, xor_row=False)
    MAPPERS[f"KVC{_r}"] = make_kv_mapper(_cols, xor_in_set=True, xor_row=False)
    MAPPERS[f"KVX{_r}"] = make_kv_mapper(_cols, xor_in_set=True, xor_row=True)
    MAPPERS[f"KVX{_r}F"] = make_kv_mapper(_cols, xor_in_set=True, xor_row=True, version=2)  # B4b
    MAPPERS[f"KVX{_r}H"] = make_kv_mapper(_cols, xor_in_set=True, xor_row=True, version=3)  # B4b2
    MAPPERS[f"KVX{_r}J"] = make_kv_mapper(_cols, xor_in_set=True, xor_row=True, version=4)  # B4b2
    MAPPERS[f"KVX{_r}N"] = make_kv_mapper(_cols, xor_in_set=True, xor_row=True, version=5)  # B4g


# B4i: KVP128 = KVX128 with its two lowest fields swapped (a fixed bit permutation
# in front, so still a bijection). Unit bits 0-1 pick PC/SID, bits 2-3 the column
# run. Each bank still gets a 4-column run, but spread over a 512 B block: a
# sequential stream rotates PC/SID every 32 B (as fast as KVX128 or faster), while
# a stream that touches every 4th channel-local unit (a per-head stream behind the
# 16-channel 32 B interleave) stays in one bank and gets row hits, like KVX512.
def _swap_low_fields(base, w=2):
    m = (1 << w) - 1

    def f(a):
        a = np.asarray(a, dtype=np.int64)
        p = (a & ~np.int64((1 << 2 * w) - 1)) | ((a & m) << w) | ((a >> w) & m)
        return base(p)

    return f


for _s in ("", "F", "H", "J", "N"):
    MAPPERS[f"KVP128{_s}"] = _swap_low_fields(MAPPERS[f"KVX128{_s}"])

def encode_robaracoch(d):
    """Inverse of map_robaracoch: level fields -> byte address.

    Ramulator's RoBaRaCoCh is a pure bit-slice mapper, so writing
    encode_robaracoch(decode(a, M)) into a trace and simulating it under
    RoBaRaCoCh reproduces mapper M exactly (one channel). This is how
    candidate mappers run in Ramulator without C++ changes.
    """
    a = np.zeros_like(d["row"])
    for lv in reversed(["col", "pc", "sid", "bg", "ba", "row"]):
        a = (a << BITS[lv]) | d[lv]
    return a * TX_BYTES


def check_bijection(mapper, chunk_bits=24):
    """Exhaustively check that `mapper` is a bijection over one channel (2^28 x 32 B)."""
    total = sum(BITS.values())
    seen = np.zeros(1 << total, dtype=bool)
    for start in range(0, 1 << total, 1 << chunk_bits):
        a = np.arange(start, start + (1 << chunk_bits), dtype=np.int64)
        idx = encode_robaracoch(MAPPERS[mapper](a)) // TX_BYTES
        if idx.min() < 0 or idx.max() >= (1 << total) or seen[idx].any() or len(np.unique(idx)) != len(idx):
            return False
        seen[idx] = True
    return bool(seen.all())


# ---------------------------------------------------------------------------
# B4c: region-aware mapping. The serving engine knows which address ranges hold
# weights (attention weights, MoE experts) and which hold the KV cache; a few
# range registers in the controller pick the mapping per region. Every mapper
# here keeps the row field and only permutes within a 64 KB row-set (x channels),
# so mixing mappers per aligned region is still a bijection.
HASH_SUFFIX = {1: "", 2: "F", 3: "H", 4: "J", 5: "N"}
REGION_MAPPERS = {f"RA128{s}": (f"KVX128{s}", f"MOP4CLXORX{s}") for s in HASH_SUFFIX.values()}
# B9: run size per region at 16 channels. KV keeps KVX128; weight / expert regions
# use a layout whose per-bank run survives the 32 B channel interleave
# (KVP128: run spread over 512 B; KVX512: 512 B run). Per channel, v1 hash.
REGION_MAPPERS["RWP128"] = ("KVX128", "KVP128")
REGION_MAPPERS["RWX512"] = ("KVX128", "KVX512")
# C4c / Stage C layouts R2 / R3: split per-head KV region on KVP128, weights on KVX128 (RPX128)
# or on the prior-art hash (RPA128). R0 = KVX128, R1 = RA128.
REGION_MAPPERS["RPX128"] = ("KVP128", "KVX128")
REGION_MAPPERS["RPA128"] = ("KVP128", "MOP4CLXORX")
ROWSET_BYTES = TX_BYTES << (sum(BITS.values()) - BITS["row"])  # 64 KB


def regions_from_meta(meta):
    """Weight regions [(lo, hi)) in bytes declared by a trace's generator meta; the
    rest of memory (KV cache, or anything undeclared) uses the KV mapping."""
    pat, a = meta.get("pattern"), meta.get("args", {})
    if pat == "moe":
        return [(0, meta["footprint"])]
    if pat == "mixed":
        kv_end = a["attn_bytes"] + a["kv_region_bytes"]
        return [(0, a["attn_bytes"]), (kv_end, meta["footprint"])]
    return []


def _region_mask(addrs, regions, align):
    w = np.zeros(len(addrs), dtype=bool)
    for lo, hi in regions:
        if lo % align or hi % align:
            raise SystemExit(f"region {lo:#x}-{hi:#x} not aligned to {align} B; mapping would not be a bijection")
        w |= (addrs >= lo) & (addrs < hi)
    return w


# ---------------------------------------------------------------------------
# B4d: several channels. Ramulator's CacheLineInterleave (interleave_bits=0)
# takes the channel from the bits just above the 32 B request and hands the rest
# (intra-channel address) to the per-channel mapper; it is a pure bit slice, so
# the remap trick stays exact: encode_mc() puts each request's (channel, fields)
# where CacheLineInterleave + RoBaRaCoCh decode them.
#   baselines / single-channel candidates: CacheLineInterleave + that mapper
#   <cand>M (channel-aware): channel bits right above the 128 B run, plus a row
#     hash XOR-ed into the channel (same for prior art and proposal)
MC_KINDS = {}
for _s in HASH_SUFFIX.values():
    MC_KINDS[f"KVX128{_s}M"] = ("run", f"KVX128{_s}")
    MC_KINDS[f"MOP4CLXORX{_s}M"] = ("cli", f"MOP4CLXORX{_s}")
    MC_KINDS[f"RA128{_s}M"] = ("ra", f"RA128{_s}")


# Baselines with a coarser channel interleave (Ramulator CacheLineInterleave with
# interleave_bits=3: 256 B per channel before moving on), for a fairer oracle.
for _b in ("RoBaRaCoCh", "MOP4CLXOR"):
    MC_KINDS[f"{_b}.I256"] = ("ilv", _b)
ILV_BITS = 3  # 256 B = 8 x 32 B
# B4h: the proposal behind a coarser channel interleave, so a 128 B run (or two)
# stays in one channel. Same "ilv" decode (plain bit slice, no channel hash).
ILV_OF = {}
for _m in ("KVX128", "KVX128H"):
    for _bits, _tag in ((2, "I128"), (3, "I256")):
        MC_KINDS[f"{_m}.{_tag}"] = ("ilv", _m)
        ILV_OF[f"{_m}.{_tag}"] = _bits


def chan_hash(row, wbits):
    """Channel bits XOR-ed in for a row: row bit i -> pattern (i mod (2^w - 1)) + 1,
    so every row bit moves the channel and (for >= 16 channels) no two row bits cancel."""
    h = np.zeros_like(row)
    if wbits == 0:
        return h
    n = (1 << wbits) - 1
    for i in range(BITS["row"]):
        h ^= ((row >> i) & 1) * ((i % n) + 1)
    return h


def _decode_units(a, mapper, meta=None, channels=1):
    """32 B-unit addresses -> dict of level arrays (+ "ch")."""
    wbits = int(np.log2(channels))
    if 1 << wbits != channels:
        raise SystemExit("channels must be a power of two")
    if mapper in MC_KINDS:
        kind, inner = MC_KINDS[mapper]
        if kind == "ilv":
            ib = ILV_OF.get(mapper, ILV_BITS)
            low, rest = _take(a, ib)
            ch, rest = _take(rest, wbits)
            out = MAPPERS[inner](low | (rest << ib))
            out["ch"] = ch
            return out  # a plain Ramulator configuration: no channel hash
        if kind == "cli":
            out = _decode_units(a, inner, meta, channels)
        elif kind == "run":
            run_bits = 2  # 128 B run = 4 x 32 B
            lo, rest = _take(a, run_bits)
            ch, rest = _take(rest, wbits)
            out = MAPPERS[inner](lo | (rest << run_bits))
            out["ch"] = ch
        else:  # region-aware: KV region channel-aware, weight regions as prior art
            kv_m, w_m = REGION_MAPPERS[inner]
            wmask = _region_mask(a * TX_BYTES, regions_from_meta(meta or {}), ROWSET_BYTES * channels)
            out = _decode_units(a, kv_m + "M", meta, channels)
            if wmask.any():
                ow = _decode_units(a, w_m + "M", meta, channels)
                for k in out:
                    out[k] = np.where(wmask, ow[k], out[k])
            return out  # each part already hashed its channel
        out["ch"] = out["ch"] ^ chan_hash(out["row"], wbits)
        return out
    ch, intra = _take(a, wbits)
    if mapper in REGION_MAPPERS:
        if meta is None:
            raise SystemExit(f"{mapper} needs the trace meta (its regions)")
        kv_m, w_m = REGION_MAPPERS[mapper]
        wmask = _region_mask(a * TX_BYTES, regions_from_meta(meta), ROWSET_BYTES * channels)
        out = MAPPERS[kv_m](intra)
        if wmask.any():
            ow = MAPPERS[w_m](intra)
            for k in out:
                out[k] = np.where(wmask, ow[k], out[k])
    else:
        out = MAPPERS[mapper](intra)
    out["ch"] = ch
    return out


def all_mappers():
    return list(MAPPERS) + list(REGION_MAPPERS) + list(MC_KINDS)


def encode_mc(d, channels):
    """Inverse of CacheLineInterleave + RoBaRaCoCh: (ch, fields) -> byte address."""
    wbits = int(np.log2(channels))
    return ((encode_robaracoch(d) // TX_BYTES) << wbits | d["ch"]) * TX_BYTES


def check_bijection_mc(mapper, channels, meta=None, chunk_bits=24):
    """Exhaustive bijection check over `channels` channels (2^28 x channels x 32 B)."""
    total = sum(BITS.values()) + int(np.log2(channels))
    seen = np.zeros(1 << total, dtype=bool)
    for start in range(0, 1 << total, 1 << chunk_bits):
        a = np.arange(start, start + (1 << chunk_bits), dtype=np.int64)
        idx = encode_mc(_decode_units(a, mapper, meta, channels), channels) // TX_BYTES
        if idx.min() < 0 or idx.max() >= (1 << total) or seen[idx].any() or len(np.unique(idx)) != len(idx):
            return False
        seen[idx] = True
    return bool(seen.all())


def decode(addrs, mapper, meta=None, channels=1):
    """Byte addresses -> dict of level arrays plus a flat bank id (0..63) and "ch"."""
    a = np.asarray(addrs, dtype=np.int64) // TX_BYTES
    d = _decode_units(a, mapper, meta, channels)
    d["bank"] = (((d["pc"] << BITS["sid"] | d["sid"]) << BITS["bg"] | d["bg"]) << BITS["ba"]) | d["ba"]
    return d


def rowbuffer(addrs, mapper):
    """In-order open-page model. Returns totals and per-bank hit/miss/conflict counts."""
    d = decode(addrs, mapper)
    bank, row = d["bank"], d["row"]
    order = np.argsort(bank, kind="stable")  # keeps program order within each bank
    b, r = bank[order], row[order]
    first = np.ones(len(b), dtype=bool)
    first[1:] = b[1:] != b[:-1]
    same = np.zeros(len(b), dtype=bool)
    same[1:] = r[1:] == r[:-1]
    hit = ~first & same
    conflict = ~first & ~same
    per_bank = {
        k: np.bincount(b[m], minlength=N_BANKS)
        for k, m in (("hits", hit), ("misses", first), ("conflicts", conflict))
    }
    per_bank["accesses"] = np.bincount(b, minlength=N_BANKS)
    n = len(b)
    return {
        "hit_rate": hit.sum() / n,
        "miss_rate": first.sum() / n,
        "conflict_rate": conflict.sum() / n,
        "banks_used": int(np.count_nonzero(per_bank["accesses"])),
        # max/mean bank load; 1.0 = perfectly balanced over all 64 banks.
        "bank_imbalance": float(per_bank["accesses"].max() / (n / N_BANKS)),
    }, per_bank


def window_spread(addrs, mapper, window=64):
    """Short-term parallelism: per window of consecutive requests, how many of the
    16 bank-group units (PC x SID x BG) and of the 2 pseudo-channels are touched.

    Total per-bank load can be perfectly balanced while every short window sits in
    one bank group; this measures the latter.
    """
    d = decode(addrs, mapper)
    n = len(d["pc"]) // window * window
    unit = ((d["pc"] << 3) | (d["sid"] << 2) | d["bg"])[:n].reshape(-1, window)
    pc = d["pc"][:n].reshape(-1, window)
    s = np.sort(unit, axis=1)
    return {
        "bg_units_per_window": float((1 + np.count_nonzero(np.diff(s, axis=1), axis=1)).mean()),
        "pcs_per_window": float((1 + (pc.min(1) != pc.max(1))).mean()),
    }


def read_trace(path):
    """Addresses of a LoadStoreTrace file (LD/ST <addr> per line)."""
    return np.loadtxt(path, dtype=np.int64, usecols=1, converters={1: int})


def remap_trace(src, dst, mapper, channels=1):
    """Write src with every address rewritten so that Ramulator's CacheLineInterleave +
    RoBaRaCoCh decode it as `mapper` would on `channels` channels.

    The sidecar meta gets "remap": mapper (and "remap_channels" if > 1); run_one.py
    checks both. Region-aware mappers read their regions from the source meta.
    """
    meta = {}
    if os.path.exists(src + ".meta.json"):
        with open(src + ".meta.json") as f:
            meta = json.load(f)
    ops = np.loadtxt(src, dtype=str, usecols=0)
    addrs = read_trace(src)
    if addrs.max() >= (TX_BYTES << sum(BITS.values())) * channels:
        raise SystemExit(f"{src}: addresses exceed {channels} HBM3 channel(s)")
    d = _decode_units(addrs // TX_BYTES, mapper, meta, channels)
    new = encode_robaracoch(d) if channels == 1 else encode_mc(d, channels)
    tmp = dst + ".tmp"
    with open(tmp, "w") as f:
        for i in range(0, len(new), 1 << 18):
            f.write("".join(f"{o} {int(x)}\n" for o, x in zip(ops[i:i + (1 << 18)], new[i:i + (1 << 18)])))
    os.replace(tmp, dst)
    meta.update(remap=mapper, remap_src=os.path.basename(src))
    if channels > 1:
        meta["remap_channels"] = channels
    with open(dst + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mapper", default="RoBaRaCoCh", choices=sorted(all_mappers()))
    p.add_argument("--channels", type=int, default=1)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--decode", nargs="+", type=lambda s: int(s, 0), help="byte addresses to decode")
    g.add_argument("--trace", help="trace file to run through the row-buffer model")
    args = p.parse_args(argv)

    if args.decode:
        d = decode(args.decode, args.mapper, channels=args.channels)
        print("addr        " + " ".join(f"{k:>5s}" for k in LEVELS + ["bank"]))
        for i, a in enumerate(args.decode):
            print(f"{a:#010x}  " + " ".join(f"{int(d[k][i]):5d}" for k in LEVELS + ["bank"]))
    else:
        tot, _ = rowbuffer(read_trace(args.trace), args.mapper)
        print(json.dumps({k: round(float(v), 4) for k, v in tot.items()}))


if __name__ == "__main__":
    main()
