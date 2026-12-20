#!/usr/bin/env python3
"""B7b (plan step 2b): how real vLLM decode kernels move through memory.

  python real/analyze_nvbit.py <capture.bin> [...]     -> results/partB_proposal/b7b_real_kernels_nvbit/nvbit_stats.csv

Input: records from bench/nvbit_amcas (real/nvbit_rec.py), one file per capture,
with the <file>.launches sidecar (kernel names, grids, opcode ids).

Per captured launch:
  timing (warp entry / exit marks; present in both modes):
    CTA duration = last warp exit - first warp entry; waves = CTAs per SM.
    d_dur   = sqrt(3) * cv of 1 / duration over first-wave CTAs (the B7a d,
              valid when CTAs do equal work: MoE tiles, equal-context attention)
  memory (mode 1 only; instrumentation slows every load, so timing is distorted
  but per-CTA order and addresses are real):
    bytes per CTA (unique 32 B sectors), speed = bytes / active time,
    d_rate  = sqrt(3) * cv of speeds (exactly the B7a d),
    start skew (bytes of progress, p50 / p90) and pos spread (median over sample
    times of the p10-p90 progress range of the CTAs active then), as in B7a,
    granule = mean contiguous bytes a CTA reads before jumping (sector order),
    and the merged real-order sector stream (written as a Ramulator trace with
    --trace-out, addresses compacted per 2 MiB page).
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nvbit_rec as nr  # noqa: E402

SECTOR = 32
PAGE = 2 << 20


def opcode_sizes(launch_file):
    """opcode id -> bytes per lane, parsed from the '#   opid N = OPC' lines."""
    sizes = {}
    with open(launch_file) as f:
        for line in f:
            m = re.match(r"#\s+opid (\d+) = (\S+)", line)
            if m:
                opc = m.group(2)
                w = re.search(r"\.(8|16|32|64|128)(?:\.|$)", opc)
                bits = int(w.group(1)) if w and int(w.group(1)) > 8 else 32
                if "LDGSTS" in opc and not w:
                    bits = 32
                sizes[int(m.group(1))] = (bits // 8, opc)
    return sizes


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else np.nan


def cta_key(r):
    return (r["cta_x"].astype(np.int64) << 40) | (r["cta_y"].astype(np.int64) << 20) | r["cta_z"].astype(np.int64)


def timing_stats(r):
    ent, ext = r[r["kind"] == 1], r[r["kind"] == 2]
    if not len(ent) or not len(ext):
        return {}
    ke, kx = cta_key(ent), cta_key(ext)
    s = pd.Series(ent["t"].astype(np.int64)).groupby(ke).min()
    e = pd.Series(ext["t"].astype(np.int64)).groupby(kx).max()
    sm = pd.Series(ent["sm"]).groupby(ke).first()
    d = pd.DataFrame({"start": s, "end": e, "sm": sm}).dropna()
    d["dur"] = d.end - d.start
    t0 = d.start.min()
    # first wave: the first CTA on each SM slot; approximated as CTAs that start
    # before the earliest CTA end (no SM slot has been recycled yet)
    first = d[d.start < d.end.min()]
    inv = 1.0 / first.dur.clip(lower=1)
    return {"ctas": len(d), "first-wave ctas": len(first), "kernel us": (d.end.max() - t0) / 1e3,
            "cta dur us p50": d.dur.median() / 1e3, "cta dur us p10": pct(d.dur, 10) / 1e3,
            "cta dur us p90": pct(d.dur, 90) / 1e3, "first-wave start skew us p90": pct(first.start - t0, 90) / 1e3,
            "d_dur (first wave)": float(np.sqrt(3) * inv.std() / inv.mean()) if len(first) > 1 else np.nan}


def sectors_of(m, sizes):
    """Per memory record: unique 32 B sectors touched (lane address .. + size). Vectorised."""
    sz = np.array([sizes.get(int(o), (4, ""))[0] for o in m["op"]], dtype=np.int64)
    lanes = ((m["mask"].astype(np.int64)[:, None] >> np.arange(32)) & 1).astype(bool)
    a = m["addrs"].astype(np.int64)
    rec = np.broadcast_to(np.arange(len(m))[:, None], a.shape)
    s0, s1 = a // SECTOR, (a + sz[:, None] - 1) // SECTOR
    r = np.concatenate([rec[lanes], rec[lanes]])
    sec = np.concatenate([s0[lanes], s1[lanes]])
    o = np.lexsort((sec, r))
    r, sec = r[o], sec[o]
    keep = np.ones(len(r), bool)
    keep[1:] = (r[1:] != r[:-1]) | (sec[1:] != sec[:-1])
    return r[keep], sec[keep]


def memory_stats(m, sizes, n_samples=32):
    m = m[np.argsort(m["t"], kind="stable")]
    loads = np.array(["LD" in sizes.get(int(o), (0, ""))[1] for o in m["op"]])
    m = m[loads]
    if not len(m):
        return {}, None
    rec, sec = sectors_of(m, sizes)
    t = m["t"].astype(np.int64)[rec]
    cta = cta_key(m)[rec]
    df = pd.DataFrame({"t": t, "cta": cta, "sec": sec})
    g = df.groupby("cta")
    first, last, nb = g.t.min(), g.t.max(), g.sec.nunique() * SECTOR
    act = (last - first).clip(lower=1)
    rate = nb / act  # bytes per ns
    mean_rate = rate.mean()
    skew = (first - first.min()) * mean_rate
    # progress spread at sample times, over CTAs active then
    ts = np.linspace(first.min(), last.max(), n_samples + 2)[1:-1]
    cum = {k: (v.t.values, np.arange(1, len(v) + 1) * SECTOR) for k, v in g}
    spreads = []
    for tt in ts:
        pos = [c[np.searchsorted(tm, tt, side="right") - 1] for k, (tm, c) in cum.items()
               if first[k] <= tt <= last[k] and np.searchsorted(tm, tt, side="right") > 0]
        if len(pos) >= 8:
            spreads.append(pct(pos, 90) - pct(pos, 10))
    # granule: contiguous bytes per CTA in its own sector order (first touch only)
    runs = []
    for k, v in g:
        s = pd.unique(v.sec.values)
        if len(s) > 1:
            runs.append(len(s) / (np.count_nonzero(np.diff(s) != 1) + 1) * SECTOR)
    st = {"load sectors (unique)": int(df.sec.nunique()), "bytes per cta p50": float(nb.median()),
          "d_rate": float(np.sqrt(3) * rate.std() / mean_rate), "start skew B p50": pct(skew, 50),
          "start skew B p90": pct(skew, 90), "pos spread p10-p90 B": float(np.median(spreads)) if spreads else np.nan,
          "granule B (cta contiguous run)": float(np.mean(runs)) if runs else np.nan}
    # real-order stream: first touch of each sector in global time order
    order = df.sort_values("t", kind="stable").drop_duplicates("sec")
    # per-CTA streams (own first-touch order), CTAs ordered by start time
    ctas = [v.sort_values("t", kind="stable").sec.drop_duplicates().values * SECTOR
            for _, v in sorted(g, key=lambda kv: kv[1].t.min())]
    return st, (order.sec.values * SECTOR, ctas)


def compact(addrs):
    """Map virtual addresses into a dense range, keeping offsets inside 2 MiB pages."""
    pages = addrs // PAGE
    uniq, inv = np.unique(pages, return_inverse=True)
    return inv * PAGE + addrs % PAGE, len(uniq)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("captures", nargs="+")
    p.add_argument("--trace-out", default=None, help="directory for real-order Ramulator traces")
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "partB_proposal", "b7b_real_kernels_nvbit",
                                                 "nvbit_stats.csv"))
    a = p.parse_args()
    rows = []
    for path in a.captures:
        sizes = opcode_sizes(path + ".launches")
        names = {L["launch"]: L for L in nr.launches(path + ".launches") if L["captured"]}
        r = nr.read(path)
        for lid in np.unique(r["launch"]):
            rr = r[r["launch"] == lid]
            L = names.get(int(lid), {"name": "?", "grid": (), "idx": -1})
            row = {"capture": os.path.basename(path), "launch": int(lid), "matched idx": L["idx"],
                   "kernel": L["name"][:60], "grid": "x".join(map(str, L["grid"]))}
            row.update(timing_stats(rr))
            mem = rr[rr["kind"] == 0]
            if len(mem):
                st, stream = memory_stats(mem, sizes)
                row.update(st)
                if a.trace_out is not None and stream is not None:
                    os.makedirs(a.trace_out, exist_ok=True)
                    stream, ctas = stream
                    addrs, npages = compact(stream)
                    row["trace pages (2 MiB)"] = npages
                    tp = os.path.join(a.trace_out, f"{os.path.basename(path)}_L{lid}.trace")
                    with open(tp, "w") as f:
                        f.write("".join(f"LD {int(x)}\n" for x in addrs))
                    row["trace"] = tp
                    # per-CTA streams, compacted with the same page map
                    pages = np.unique(stream // PAGE)
                    cc = [np.searchsorted(pages, c // PAGE) * PAGE + c % PAGE for c in ctas]
                    np.savez_compressed(tp.replace(".trace", ".ctas.npz"), lens=np.array([len(c) for c in cc]),
                                        addrs=np.concatenate(cc))
            rows.append(row)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.to_csv(a.out, index=False, float_format="%.4g")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(df.drop(columns=[c for c in ("trace",) if c in df]).to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()
