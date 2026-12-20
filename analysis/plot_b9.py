#!/usr/bin/env python3
"""B9: run size per region at 16 channels.

  python plot_b9.py [dev]  -> results/partB_proposal/b9_weight_run_size/{b9_dev.csv, b9_conf.csv, b9_b7.csv, b9_final.csv}

KV keeps KVX128; weight / expert regions use KVP128 (RWP128) or KVX512 (RWX512).
Decision rule (configs/b9_*.yaml, fixed before results): on dev seeds 24-26 pick the
candidate with the higher geomean vs KVX128 + Adaptive over the 20 weight traces,
both worlds together; adopt only if > 1.00. Judged on seeds 30-32 (exp b8) and on
the B7 real traces. On b7b real kernels the MoE GEMM traces read only expert
weights (activations are L2 hits), so the rule there = KVP128 / KVX512 on the
moe traces and KVX128 on attention (runs from B4h / B4i).
"Final" = LA (KVP128 on split per-head KV) + the chosen weight rule, KVX128 elsewhere.
"""
import os
import sys

import numpy as np
import pandas as pd

from common import load, res_dir
from plot_b4b import DRIFT, FIXED, gm

RES = res_dir("b9")
BASE16 = ["RoBaRaCoCh", "MOP4CLXOR", "RoBaRaCoCh.I256", "MOP4CLXOR.I256"]
CAND = {"RWP128": "KVP128", "RWX512": "KVX512"}


def pivot(exp):
    d = load(exp)
    d = d[d.channels == 16]
    bw = d.pivot_table(index="trace_name", columns=["mapper", "policy"], values="bw_MBps") / 1e3
    return bw, bw[[(m, p) for m in BASE16 for p in FIXED if (m, p) in bw.columns]].max(axis=1)


def split_per_head(t):
    return "per_head" in t or "split_head" in t


def weight_rows(bw, exp):
    if exp == "b7b":  # whole-trace weights: the MoE GEMM kernels
        return {c: pd.Series([bw[(w, "Adaptive")][t] if "moe" in t else bw[("KVX128", "Adaptive")][t]
                              for t in bw.index], index=bw.index) for c, w in CAND.items()}
    out = {}
    for c in CAND:
        s = bw[("KVX128", "Adaptive")].copy()
        if (c, "Adaptive") in bw.columns:
            r = bw[(c, "Adaptive")].dropna()
            s[r.index] = r
        out[c] = s
    return out


def table(exp, groups):
    bw, oracle = pivot(exp)
    kvx = bw[("KVX128", "Adaptive")]
    w = weight_rows(bw, exp)
    s = {"prior art": bw[("MOP4CLXORX", "ClosedCAP4")], "KVX128": kvx}
    if ("KVP128", "Adaptive") in bw.columns:
        kvp = bw[("KVP128", "Adaptive")]
        la = pd.Series([kvp[t] if split_per_head(t) else kvx[t] for t in bw.index], index=bw.index)
        s["LA"] = la
        for c in CAND:
            s[f"LA + {c}"] = pd.Series([la[t] if split_per_head(t) else w[c][t] for t in bw.index], index=bw.index)
    else:
        s.update(w)
    rows = []
    for g, ts in groups(bw).items():
        ts = [t for t in ts if t in bw.index]
        for n, v in s.items():
            v = v[ts].dropna()
            rows.append({"exp": exp, "group": g, "config": n, "n": len(v), "vs oracle": gm(v / oracle[v.index]),
                         "vs KVX128": gm(v / kvx[v.index]), "worst": float((v / oracle[v.index]).min())})
    return pd.DataFrame(rows)


def wtraces(bw, cand="RWP128"):
    return list(bw[(cand, "Adaptive")].dropna().index) if (cand, "Adaptive") in bw.columns else []


def main():
    pd.set_option("display.width", 250)
    worlds = lambda f: lambda bw: {"lock step": [t for t in f(bw) if not t.endswith(DRIFT)],
                                   "drift 2%": [t for t in f(bw) if t.endswith(DRIFT)], "both": f(bw)}
    dev = table("b4g", worlds(wtraces))
    dev.to_csv(os.path.join(RES, "b9_dev.csv"), index=False, float_format="%.3f")
    print("DEV (seeds 24-26, 20 weight traces):")
    print(dev.round(3).to_string(index=False))
    both = dev[(dev.group == "both") & dev.config.str.replace("LA + ", "").isin(list(CAND))].assign(config=lambda x: x.config.str.replace("LA + ", "")).set_index("config")["vs KVX128"]
    pick = both.idxmax()
    print(f"\nRule -> {pick} ({both[pick]:.3f} vs KVX128; adopt: {both[pick] > 1.0})")
    if len(sys.argv) > 1 and sys.argv[1] == "dev":
        return
    conf = table("b8", worlds(lambda bw: list(bw.index)))
    conf_w = table("b8", worlds(wtraces))
    conf_w["group"] = "weight traces, " + conf_w["group"]
    conf = pd.concat([conf, conf_w])
    conf.to_csv(os.path.join(RES, "b9_conf.csv"), index=False, float_format="%.3f")
    print("\nCONFIRMATION (seeds 30-32, 16 ch):")
    print(conf.round(3).to_string(index=False))
    b7c = table("b7c", lambda bw: {"real lock": [t for t in wtraces(bw) if t.startswith("r_") and not t.endswith(DRIFT)],
                                   "real drift": [t for t in wtraces(bw) if t.startswith("r_") and t.endswith(DRIFT)],
                                   "twins": [t for t in wtraces(bw) if t.startswith("s_")]})
    b7b = table("b7b", lambda bw: {"moe kernels": [t for t in bw.index if "moe" in t],
                                   "all kernels": list(bw.index)})
    b7 = pd.concat([b7c, b7b])
    b7.to_csv(os.path.join(RES, "b9_b7.csv"), index=False, float_format="%.3f")
    print("\nB7 real traces, 16 ch:")
    print(b7.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
