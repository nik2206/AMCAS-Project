#!/usr/bin/env python3
"""B4i: layout-aware mapping at 16 channels.

  python plot_b4i.py  -> results/partB_proposal/b4i_layout_aware_kvp128/{b4i_worlds.csv, b4i_per_trace.csv, b4i_b7.csv}

KVP128 = KVX128 with PC/SID rotated below the 4-column run (sim/dram_model.py).
Rule fixed on spent seeds 24-26 (exp b4g): KV regions with the split per-head
layout use KVP128, everything else KVX128 (range registers, as in B4c).
"LA v1/v3" = that rule with the v1/v3 hash. Checked on seeds 27-29 (exp b4h,
never used for this choice) and on the B7 traces (seeds 21-23, 16 ch).
"""
import os

import numpy as np
import pandas as pd

from common import load, res_dir
from plot_b4b import CLASSES, DRIFT, FIXED, base_of, cls_of, gm

RES = res_dir("b4i")
BASE = ["RoBaRaCoCh", "MOP4CLXOR", "RoBaRaCoCh.I256", "MOP4CLXOR.I256"]
PA = ("MOP4CLXORX", "ClosedCAP4")


def split_per_head(t):
    """Split-layout KV read per head (the synthetic per_head traces, B7 split_head)."""
    return "per_head" in t or "split_head" in t


def series(bw):
    out = {"prior art v1": bw[PA]}
    for v, s in (("v1", ""), ("v3", "H")):
        if (f"KVX128{s}", "Adaptive") not in bw.columns:
            continue
        kvx, kvp = bw[(f"KVX128{s}", "Adaptive")], bw[(f"KVP128{s}", "Adaptive")]
        out[f"KVX128 {v}"] = kvx
        out[f"KVP128 {v}"] = kvp
        out[f"LA {v}"] = pd.Series([kvp[t] if split_per_head(t) else kvx[t] for t in bw.index], index=bw.index)
    if ("KVX512", "Adaptive") in bw.columns:
        out["KVX512 v1"] = bw[("KVX512", "Adaptive")]
    return out


def table(bw, oracle, groups):
    s = series(bw)
    rows = []
    for g, ts in groups.items():
        for n, v in s.items():
            r = {"group": g, "config": n, "n": len(ts), "all": gm(v[ts] / oracle[ts])}
            for _, cl in CLASSES:
                idx = [t for t in ts if t.startswith("a") and cls_of(t) == cl]
                r[cl] = gm(v[idx] / oracle[idx]) if idx else np.nan
            r["vs KVX128 v1"] = gm(v[ts] / s["KVX128 v1"][ts])
            r["worst"] = float((v[ts] / oracle[ts]).min())
            rows.append(r)
    return pd.DataFrame(rows)


def pivot(exp):
    d = load(exp)
    d = d[d.channels == 16]
    bw = d.pivot_table(index="trace_name", columns=["mapper", "policy"], values="bw_MBps") / 1e3
    return bw, bw[[(m, p) for m in BASE for p in FIXED]].max(axis=1)


def main():
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)
    bw, oracle = pivot("b4h")
    multi = [t for t in bw.index if t.endswith(DRIFT)]
    wt = table(bw, oracle, {"lock step": [t for t in bw.index if not t.endswith(DRIFT)],
                            "lock step MS": [base_of(t) for t in multi], "drift 2%": multi})
    wt.to_csv(os.path.join(RES, "b4i_worlds.csv"), index=False, float_format="%.3f")
    print("Synthetic, 16 ch, seeds 27-29 (geomean vs oracle):")
    print(wt.round(3).to_string(index=False))
    pt = pd.DataFrame({"oracle": oracle, **series(bw)})
    pt.to_csv(os.path.join(RES, "b4i_per_trace.csv"), float_format="%.3f")
    out = []
    for exp in ("b7c", "b7b"):
        bw, oracle = pivot(exp)
        if exp == "b7c":
            g = {"real, lock step": [t for t in bw.index if t.startswith("r_") and not t.endswith(DRIFT)],
                 "real, drift 2%": [t for t in bw.index if t.startswith("r_") and t.endswith(DRIFT)],
                 "synthetic twin": [t for t in bw.index if t.startswith("s_")]}
        else:
            g = {"kernels, all": list(bw.index)}
        t = table(bw, oracle, g)
        t.insert(0, "exp", exp)
        out.append(t)
    b7 = pd.concat(out)
    b7.to_csv(os.path.join(RES, "b4i_b7.csv"), index=False, float_format="%.3f")
    print("\nB7, 16 ch (geomean vs oracle):")
    print(b7[["exp", "group", "config", "n", "all", "vs KVX128 v1", "worst"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
