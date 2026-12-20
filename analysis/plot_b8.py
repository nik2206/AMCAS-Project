#!/usr/bin/env python3
"""B8: final confirmation of the final design on fresh seeds 30-32.

  python plot_b8.py  -> results/partB_proposal/b8_fresh_seed_confirmation/{b8_worlds.csv, b8_per_trace.csv}

HBM3 at 1 and 16 channels, the same 41 traces as B4f-B4i (25 lock step + 16
multi-stream at 2% drift), seeds 30-32 (never used before). Every headline number
comes from this one seed set:
  oracle       best of the baselines x 5 fixed policies, per trace
               (1 ch: RoBaRaCoCh, MOP4CLXOR; 16 ch: also the .I256 interleave)
  best single  MOP4CLXOR + ClosedCAP4
  prior art    MOP4CLXORX + ClosedCAP4
  proposal     KVX128 + Adaptive
  LA (16 ch)   KVP128 + Adaptive on split per-head KV traces, KVX128 elsewhere (rule from B4i)
"""
import os

import numpy as np
import pandas as pd

from common import load, res_dir
from plot_b4b import CLASSES, DRIFT, FIXED, base_of, cls_of, gm

RES = res_dir("b8")
BASE = {1: ["RoBaRaCoCh", "MOP4CLXOR"], 16: ["RoBaRaCoCh", "MOP4CLXOR", "RoBaRaCoCh.I256", "MOP4CLXOR.I256"]}


def split_per_head(t):
    return "per_head" in t or "split_head" in t


def series(bw):
    out = {"best single": bw[("MOP4CLXOR", "ClosedCAP4")], "prior art": bw[("MOP4CLXORX", "ClosedCAP4")],
           "proposal": bw[("KVX128", "Adaptive")]}
    if ("KVP128", "Adaptive") in bw.columns:
        kvx, kvp = out["proposal"], bw[("KVP128", "Adaptive")]
        out["proposal + LA"] = pd.Series([kvp[t] if split_per_head(t) else kvx[t] for t in bw.index], index=bw.index)
    return out


def main():
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)
    d = load("b8")
    rows, per = [], []
    for ch in (1, 16):
        dc = d[d.channels == ch]
        bw = dc.pivot_table(index="trace_name", columns=["mapper", "policy"], values="bw_MBps") / 1e3
        oracle = bw[[(m, p) for m in BASE[ch] for p in FIXED]].max(axis=1)
        multi = [t for t in bw.index if t.endswith(DRIFT)]
        groups = {"lock step": [t for t in bw.index if not t.endswith(DRIFT)],
                  "lock step MS": [base_of(t) for t in multi], "drift 2%": multi}
        s = series(bw)
        for g, ts in groups.items():
            for n, v in s.items():
                r = {"channels": ch, "world": g, "config": n, "n": len(ts),
                     "vs oracle": gm(v[ts] / oracle[ts]), "vs prior art": gm(v[ts] / s["prior art"][ts]),
                     "GB/s": gm(v[ts]), "worst": float((v[ts] / oracle[ts]).min())}
                for _, cl in CLASSES:
                    idx = [t for t in ts if cls_of(t) == cl]
                    r[cl] = gm(v[idx] / oracle[idx]) if idx else np.nan
                rows.append(r)
        pt = pd.DataFrame({"oracle": oracle, **s})
        pt.insert(0, "channels", ch)
        per.append(pt)
    wt = pd.DataFrame(rows)
    wt.to_csv(os.path.join(RES, "b8_worlds.csv"), index=False, float_format="%.3f")
    pd.concat(per).to_csv(os.path.join(RES, "b8_per_trace.csv"), float_format="%.3f")
    print(wt.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
