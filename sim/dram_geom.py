#!/usr/bin/env python3
"""Geometry-generic address mappers (B5: LPDDR5 / DDR5; HBM3 for cross-checking).

sim/dram_model.py is written for one HBM3 channel and is what every HBM3 result
uses. This module re-expresses the same mapper families over any single-rank,
single-channel geometry so the study can be repeated on other DRAMs:

  RoBaRaCoCh, MOP4CLXOR             Ramulator's mappers, bit for bit
  MOP4CLXORX<s>                     prior art: MOP4CLXOR + row hash
  KVX128<s>                         proposal layout: 128 B run, then the
                                    "parallel" levels (pc/sid/bg), hi column,
                                    bank, row; in-row-set XOR; row hash
  RA128<s>                          region-aware: KVX128<s> for KV / undeclared
                                    memory, MOP4CLXORX<s> for weight regions
<s> is the row-hash version ("" = v1, "H" = v3, "J" = v4; dram_model naming).
The row hash is a list of per-row-bit patterns over the hash fields
(bg, ba[, sid, pc]); see hash_patterns(). With the HBM3 geometry every mapper
here equals its dram_model counterpart (checked by `python dram_geom.py --selftest`).

Ramulator level order (channel excluded) per DRAM, and request (tx) size:
  hbm3    pc sid bg ba row col   32 B  (HBM3_16Gb_8hi)
  lpddr5  rank bg ba row col     32 B  (LPDDR5_16Gb_x16, 1 rank: rank has 0 bits)
  ddr5    rank bg ba row col     64 B  (DDR5_16Gb_x8, one 32-bit sub-channel, 1 rank)
Column bits are post-prefetch (Ramulator: column count / internal prefetch).
"""
import argparse
import json
import os
import sys

import numpy as np

GEOMS = {
    "hbm3": dict(levels=["pc", "sid", "bg", "ba", "row", "col"],
                 bits={"pc": 1, "sid": 1, "bg": 2, "ba": 2, "row": 14, "col": 5}, tx=32,
                 par=["pc", "sid", "bg"], bank=["ba"], hash_fields=["bg", "ba", "sid", "pc"]),
    "lpddr5": dict(levels=["rank", "bg", "ba", "row", "col"],
                   bits={"rank": 0, "bg": 2, "ba": 2, "row": 16, "col": 6}, tx=32,
                   par=["bg"], bank=["ba"], hash_fields=["bg", "ba"]),
    "ddr5": dict(levels=["rank", "bg", "ba", "row", "col"],
                 bits={"rank": 0, "bg": 3, "ba": 2, "row": 16, "col": 6}, tx=64,
                 par=["bg"], bank=["ba"], hash_fields=["bg", "ba"]),
}
SUFFIX_VERSION = {"": 1, "H": 3, "J": 4}


def _take(a, n):
    return a & ((1 << n) - 1), a >> n


def _fold(x, width, nbits):
    """XOR-fold the low `nbits` bits of x into `width` bits."""
    h = np.zeros_like(x)
    if width == 0:
        return h
    for s in range(0, nbits, width):
        h ^= (x >> s) & ((1 << width) - 1)
    return h


class Geometry:
    def __init__(self, name):
        g = GEOMS[name]
        self.name, self.levels, self.bits, self.tx = name, g["levels"], g["bits"], g["tx"]
        self.par, self.bank, self.hash_fields = g["par"], g["bank"], g["hash_fields"]
        self.pre_row = self.levels[: self.levels.index("row")]
        self.total_bits = sum(self.bits.values())
        self.rowset_bytes = self.tx << (self.total_bits - self.bits["row"])
        self.hash_width = sum(self.bits[f] for f in self.hash_fields)

    # --- Ramulator's mappers -------------------------------------------------
    def robaracoch(self, a):
        out = {}
        out["col"], a = _take(a, self.bits["col"])
        for lv in self.levels[:-1]:
            out[lv], a = _take(a, self.bits[lv])
        return out

    def mop4clxor(self, a):
        out = {}
        col, a = _take(a, 2)
        for lv in self.pre_row:
            out[lv], a = _take(a, self.bits[lv])
        hi, a = _take(a, self.bits["col"] - 2)
        out["col"] = col + (hi << 2)
        out["row"] = a
        shift = 0
        for lv in self.pre_row:
            if self.bits[lv] > 0:
                out[lv] = out[lv] ^ ((out["col"] >> shift) & ((1 << self.bits[lv]) - 1))
                shift += self.bits[lv]
        # Ramulator's XOR loop runs over every level below the column, the row
        # included: column bits left over after the bank-side levels flip low row
        # bits (none on HBM3: 6 bank-side bits >= 5 column bits).
        out["row"] = out["row"] ^ ((out["col"] >> shift) & ((1 << self.bits["row"]) - 1))
        return out

    def encode(self, d):
        """Inverse of robaracoch: fields -> byte address."""
        a = np.zeros_like(d["row"])
        for lv in reversed(["col"] + self.levels[:-1]):
            a = (a << self.bits[lv]) | d[lv]
        return a * self.tx

    # --- row hash ------------------------------------------------------------
    def hash_patterns(self, version):
        """Per-row-bit patterns over the hash fields (field order hash_fields, LSB first).

        v1  row bit i -> bit (i mod W): the XOR-fold of dram_model.fold_row.
        v3  distinct odd-weight patterns with a non-zero BG part, BG part cycling
            over its non-zero values (dram_model._hash_columns((1, 2, 3)) on HBM3).
        v4  odd-weight patterns that all set the key bit: the first hash bit a
            1 KB turn of a KVX128 stream does not already span (HBM3: bg1;
            LPDDR5 / DDR5: ba0); pools keyed by the bits up to the key bit,
            visited round-robin (dram_model._hash_columns((2, 3)) on HBM3).
        If a geometry has fewer suitable patterns than row bits (LPDDR5, DDR5),
        the sequence repeats, so some row-bit pairs cancel: few banks, few patterns.
        """
        W, R = self.hash_width, self.bits["row"]
        if version == 1:
            return [1 << (i % W) for i in range(R)]
        odd = [v for v in range(1, 1 << W) if bin(v).count("1") % 2 == 1]
        if version == 3:
            bgw = self.bits["bg"]
            keys = list(range(1, 1 << bgw))
            pools = {k: sorted([v for v in odd if v & ((1 << bgw) - 1) == k], key=lambda v: (bin(v).count("1"), v))
                     for k in keys}
        elif version == 4:
            key = self.v4_key_bit()
            keys = [k for k in range(1 << (key + 1)) if k >> key & 1]
            pools = {k: sorted([v for v in odd if v & ((1 << (key + 1)) - 1) == k],
                               key=lambda v: (bin(v).count("1"), v)) for k in keys}
        else:
            raise SystemExit(f"hash version {version} not defined for generic geometries")
        order = []  # round-robin over the pools until all are used
        while any(pools[k] for k in keys):
            for k in keys:
                if pools[k]:
                    order.append(pools[k].pop(0))
        return [order[i % len(order)] for i in range(R)]

    def v4_key_bit(self):
        """First hash bit (in hash_fields order) not spanned by one 1 KB turn of a KVX128 stream."""
        run_units = 128 // self.tx
        n_runs = 1024 // (run_units * self.tx)
        spanned_bits = int(np.log2(n_runs))
        par_bits = [(lv, b) for lv in self.par for b in range(self.bits[lv])]
        spanned = set(par_bits[:spanned_bits])
        pos = 0
        for f in self.hash_fields:
            for b in range(self.bits[f]):
                if (f, b) not in spanned:
                    return pos
                pos += 1
        raise SystemExit("no unspanned hash bit")

    def apply_row_hash(self, out, version):
        pats = self.hash_patterns(version)
        h = np.zeros_like(out["row"])
        for i, p in enumerate(pats):
            h ^= ((out["row"] >> i) & 1) * p
        s = 0
        for f in self.hash_fields:
            out[f] = out[f] ^ ((h >> s) & ((1 << self.bits[f]) - 1))
            s += self.bits[f]
        return out

    # --- proposal layout -----------------------------------------------------
    def kvx(self, a, version, run_bytes=128):
        """Col[run] · par levels · Col[rest] · bank · row, in-row-set XOR, row hash."""
        run_bits = int(np.log2(run_bytes // self.tx))
        out = {}
        lo, a = _take(a, run_bits)
        for lv in self.par:
            out[lv], a = _take(a, self.bits[lv])
        hi_bits = self.bits["col"] - run_bits
        hi, a = _take(a, hi_bits)
        for lv in self.bank:
            out[lv], a = _take(a, self.bits[lv])
        for lv in self.levels:
            if lv not in out and lv not in ("row", "col"):
                out[lv], a = _take(a, self.bits[lv])  # e.g. a 0-bit rank
        out["row"], a = _take(a, self.bits["row"])
        out["col"] = lo | (hi << run_bits)
        # in-row-set XOR: hi column bits into the last parallel level (bg), raw bank
        # bits into the other parallel levels (HBM3: pc ^= ba0, sid ^= ba1)
        bank_raw = out[self.bank[0]]
        last = self.par[-1]
        out[last] = out[last] ^ _fold(hi, self.bits[last], hi_bits)
        s = 0
        for lv in self.par[:-1]:
            out[lv] = out[lv] ^ ((bank_raw >> s) & ((1 << self.bits[lv]) - 1))
            s += self.bits[lv]
        return self.apply_row_hash(out, version)

    def mapper(self, name):
        if name == "RoBaRaCoCh":
            return self.robaracoch
        if name == "MOP4CLXOR":
            return self.mop4clxor
        for prefix in ("MOP4CLXORX", "KVX128"):
            if name.startswith(prefix) and name[len(prefix):] in SUFFIX_VERSION:
                v = SUFFIX_VERSION[name[len(prefix):]]
                if prefix == "KVX128":
                    return lambda a, v=v: self.kvx(a, v)
                return lambda a, v=v: self.apply_row_hash(self.mop4clxor(a), v)
        raise SystemExit(f"unknown mapper {name} for {self.name}")

    def decode(self, addrs, name, meta=None):
        """Byte addresses -> fields; RA128<s> needs the trace meta for its regions."""
        a = np.asarray(addrs, dtype=np.int64) // self.tx
        if name.startswith("RA128") and name[len("RA128"):] in SUFFIX_VERSION:
            sfx = name[len("RA128"):]
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from dram_model import regions_from_meta
            if meta is None:
                raise SystemExit(f"{name} needs the trace meta")
            w = np.zeros(len(a), dtype=bool)
            for lo, hi in regions_from_meta(meta):
                if lo % self.rowset_bytes or hi % self.rowset_bytes:
                    raise SystemExit(f"region {lo:#x}-{hi:#x} not row-set aligned on {self.name}")
                w |= (a * self.tx >= lo) & (a * self.tx < hi)
            out = self.mapper("KVX128" + sfx)(a)
            if w.any():
                ow = self.mapper("MOP4CLXORX" + sfx)(a)
                for k in out:
                    out[k] = np.where(w, ow[k], out[k])
            return out
        return self.mapper(name)(a)

    def check_bijection(self, name, meta=None, chunk_bits=24):
        seen = np.zeros(1 << self.total_bits, dtype=bool)
        for start in range(0, 1 << self.total_bits, 1 << chunk_bits):
            a = np.arange(start, start + (1 << chunk_bits), dtype=np.int64)
            idx = self.encode(self.decode(a * self.tx, name, meta)) // self.tx
            if seen[idx].any() or len(np.unique(idx)) != len(idx):
                return False
            seen[idx] = True
        return bool(seen.all())


BASELINES = ["RoBaRaCoCh", "MOP4CLXOR"]
CANDIDATES = [f"{p}{s}" for p in ("MOP4CLXORX", "KVX128", "RA128") for s in SUFFIX_VERSION]


def remap_trace(src, dst, mapper, dram):
    """Rewrite src so Ramulator's RoBaRaCoCh on `dram` decodes it as `mapper` would."""
    geo = Geometry(dram)
    meta = {}
    if os.path.exists(src + ".meta.json"):
        with open(src + ".meta.json") as f:
            meta = json.load(f)
    ops = np.loadtxt(src, dtype=str, usecols=0)
    addrs = np.loadtxt(src, dtype=np.int64, usecols=1, converters={1: int})
    if addrs.max() >= geo.tx << geo.total_bits:
        raise SystemExit(f"{src}: addresses exceed one {dram} channel")
    if addrs.min() % geo.tx:
        raise SystemExit(f"{src}: addresses not aligned to the {geo.tx} B request size")
    new = geo.encode(geo.decode(addrs, mapper, meta))
    tmp = dst + ".tmp"
    with open(tmp, "w") as f:
        for i in range(0, len(new), 1 << 18):
            f.write("".join(f"{o} {int(x)}\n" for o, x in zip(ops[i:i + (1 << 18)], new[i:i + (1 << 18)])))
    os.replace(tmp, dst)
    meta.update(remap=mapper, remap_src=os.path.basename(src), remap_dram=dram)
    with open(dst + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def selftest():
    """HBM3 geometry must reproduce dram_model's mappers exactly; every mapper is a bijection."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import dram_model as dm
    geo = Geometry("hbm3")
    rng = np.random.default_rng(0)
    a = rng.integers(0, 1 << geo.total_bits, 1 << 22, dtype=np.int64)
    ok = True
    for name in ["RoBaRaCoCh", "MOP4CLXOR", "MOP4CLXORX", "MOP4CLXORXH", "MOP4CLXORXJ", "KVX128", "KVX128H", "KVX128J"]:
        x, y = geo.decode(a * 32, name), dm.MAPPERS[name](a)
        same = all(np.array_equal(x[k], y[k]) for k in ["pc", "sid", "bg", "ba", "row", "col"])
        print(f"hbm3 {name:12s} == dram_model: {same}")
        ok &= same
    print("hbm3 v3 patterns == dram_model.V3_COLS:", geo.hash_patterns(3) == dm.V3_COLS)
    print("hbm3 v4 patterns == dram_model.V4_COLS:", geo.hash_patterns(4) == dm.V4_COLS)
    ok &= geo.hash_patterns(3) == dm.V3_COLS and geo.hash_patterns(4) == dm.V4_COLS
    for dram in ("lpddr5", "ddr5"):
        g = Geometry(dram)
        for v in (1, 3, 4):
            print(f"{dram} v{v} patterns: {[format(p, f'0{g.hash_width}b') for p in g.hash_patterns(v)]}")
        print(f"{dram} v4 key bit: {g.v4_key_bit()} (hash fields {g.hash_fields})")
        for name in BASELINES + ["MOP4CLXORX", "MOP4CLXORXJ", "KVX128", "KVX128H", "KVX128J"]:
            b = g.check_bijection(name)
            print(f"{dram} {name:12s} bijection: {b}", flush=True)
            ok &= b
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    p.print_help()
