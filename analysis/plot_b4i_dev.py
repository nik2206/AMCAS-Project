#!/usr/bin/env python3
"""B4i dev screen: KVP128 vs KVX128 on spent seeds 24-26 (exp b4g), 1 and 16 channels. Choice only."""
import numpy as np
import pandas as pd

from common import load
from plot_b4b import CLASSES, DRIFT, FIXED, base_of, cls_of, gm

BASE = {1: ["RoBaRaCoCh", "MOP4CLXOR"], 16: ["RoBaRaCoCh", "MOP4CLXOR", "RoBaRaCoCh.I256", "MOP4CLXOR.I256"]}
CONFIGS = {"prior art v1": ("MOP4CLXORX", "ClosedCAP4"), "KVX128 v1": ("KVX128", "Adaptive"),
           "KVX128 v3": ("KVX128H", "Adaptive"), "KVP128 v1": ("KVP128", "Adaptive"),
           "KVP128 v3": ("KVP128H", "Adaptive")}


def main():
    df = load("b4g")
    rows, per = [], []
    for ch in (1, 16):
        d = df[df.channels == ch]
        bw = d.pivot_table(index="trace_name", columns=["mapper", "policy"], values="bw_MBps") / 1e3
        oracle = bw[[(m, p) for m in BASE[ch] for p in FIXED]].max(axis=1)
        traces = list(bw.index)
        multi = [t for t in traces if t.endswith(DRIFT)]
        worlds = {"lock step": [t for t in traces if not t.endswith(DRIFT)],
                  "lock step MS": [base_of(t) for t in multi], "drift 2%": multi}
        for w, ts in worlds.items():
            for n, c in CONFIGS.items():
                r = {"ch": ch, "world": w, "config": n}
                for _, cl in CLASSES + [("all", "all")]:
                    idx = [t for t in ts if cl == "all" or cls_of(t) == cl]
                    r[cl] = gm(bw.loc[idx, c] / oracle[idx]) if idx else np.nan
                r["worst"] = float((bw.loc[ts, c] / oracle[ts]).min())
                rows.append(r)
        for t in traces:
            per.append({"ch": ch, "trace": t, "oracle": oracle[t], **{n: bw.loc[t, c] for n, c in CONFIGS.items()}})
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    p = pd.DataFrame(per)
    p["KVP/KVX v1"] = p["KVP128 v1"] / p["KVX128 v1"]
    print(p.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
