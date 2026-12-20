#!/usr/bin/env python3
"""B7c (plan step 2c): real vLLM block tables and MoE routing, replayed.

  python plot_b7c.py   -> results/partB_proposal/b7c_real_vllm_inputs/{summary.csv, b7c_per_trace.csv, b7c_worlds.csv, b7c_worlds.png}

Traces come in pairs: r_<x> uses a real OLMoE-1B-7B vLLM log (block placement,
context lengths, top-8 routing; real/log_vllm.py), s_<x> is its synthetic twin
(same geometry, scattered blocks / uniform routing, median real context).
Both at 1 and 16 HBM3 channels, seeds 21-23. Oracle per trace and channel count:
best of the baselines x 5 fixed policies (with .I256 at 16 channels).
RAdaptive / RA128 ran only on traces with weight regions (moe, mix); elsewhere
they equal KVX128 + Adaptive, which fills those cells.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import INK, INK2, SURFACE, load, res_dir, style, summarize
from plot_b4b import DRIFT, FIXED, gm

RES = res_dir("b7c")
BASE = {1: ["RoBaRaCoCh", "MOP4CLXOR"], 16: ["RoBaRaCoCh", "MOP4CLXOR", "RoBaRaCoCh.I256", "MOP4CLXOR.I256"]}
CONFIGS = {
    "best single baseline": ("MOP4CLXOR", "ClosedCAP4"),
    "prior art": ("MOP4CLXORX", "ClosedCAP4"),
    "proposal": ("KVX128", "Adaptive"),
    "proposal + RAdaptive": ("KVX128", "RAdaptive"),
    "region-aware": ("RA128", "RAdaptive"),
}
KINDS = [("kv", "KV"), ("moe", "MoE"), ("mix", "decode step")]
COLORS = {"best single baseline": "#d3d1c9", "prior art": "#8c8a83", "proposal": "#eb6834",
          "proposal + RAdaptive": "#b8461b", "region-aware": "#2a78d6"}


def kind_of(t):
    return dict(KINDS)[t.split("_")[1]]


def fill(df):
    has = set(df.loc[df.policy == "RAdaptive", "trace_name"])
    src = df[(df.mapper == "KVX128") & (df.policy == "Adaptive") & ~df.trace_name.isin(has)]
    fills = []
    for m in ("KVX128", "RA128"):
        f = src.copy()
        f["mapper"], f["policy"] = m, "RAdaptive"
        fills.append(f)
    return pd.concat([df] + fills, ignore_index=True)


def analyse(df, ch):
    seed_bw = df.pivot_table(index=["trace_name", "seed"], columns=["mapper", "policy"], values="bw_MBps") / 1e3
    bw = seed_bw.groupby(level=0).mean()
    base_cols = [(m, p) for m in BASE[ch] for p in FIXED]
    need = list(CONFIGS.values()) + base_cols
    missing = [c for c in need if c not in bw.columns]
    if missing or bw[need].isna().any().any():
        raise SystemExit(f"{ch} ch: results incomplete; missing {missing}")
    oracle = bw[base_cols].max(axis=1)
    rows = []
    for t in sorted(bw.index):
        r = {"channels": ch, "trace": t, "input": "real" if t.startswith("r_") else "synthetic",
             "world": "drift 2%" if t.endswith(DRIFT) else "lock step", "kind": kind_of(t),
             "oracle_cfg": "/".join(bw.loc[t, base_cols].idxmax()), "oracle": oracle[t]}
        for name, c in CONFIGS.items():
            r[name] = bw.loc[t, c]
        rows.append(r)
    pt = pd.DataFrame(rows)
    wrows = []
    for (inp, world), g in pt.groupby(["input", "world"]):
        for name in ["oracle"] + list(CONFIGS):
            r = {"channels": ch, "input": inp, "world": world, "config": name, "n traces": len(g),
                 "geomean GBps": gm(g[name])}
            for _, k in KINDS + [("all", "all")]:
                gg = g if k == "all" else g[g.kind == k]
                r[k] = gm(gg[name] / gg["oracle"]) if len(gg) else np.nan
            r["vs prior art"] = gm(g[name] / g["prior art"])
            r["worst trace ratio"] = float((g[name] / g["oracle"]).min())
            wrows.append(r)
    return pt, pd.DataFrame(wrows)


def main():
    df = fill(load("b7c"))
    summarize(df, ["trace_name", "channels", "mapper", "policy"]).to_csv(os.path.join(RES, "summary.csv"),
                                                                        index=False, float_format="%.4f")
    pts, wts = zip(*[analyse(df[df.channels == ch], ch) for ch in (1, 16)])
    pt, wt = pd.concat(pts), pd.concat(wts)
    pt.to_csv(os.path.join(RES, "b7c_per_trace.csv"), index=False, float_format="%.3f")
    wt.to_csv(os.path.join(RES, "b7c_worlds.csv"), index=False, float_format="%.3f")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(wt[wt.config != "oracle"].round(3).to_string(index=False))
    print()
    print(pt.round(1).to_string(index=False))
    fig(wt)


def fig(wt):
    f, axes = plt.subplots(1, 4, figsize=(16, 4.4), facecolor=SURFACE, sharey=True)
    names = list(COLORS)
    for ax, (ch, world) in zip(axes, [(c, w) for c in (1, 16) for w in ("lock step", "drift 2%")]):
        style(ax)
        d = wt[(wt.channels == ch) & (wt.world == world)]
        w = 0.8 / len(names)
        for j, n in enumerate(names):
            vals = [d[(d.input == i) & (d.config == n)]["all"].iloc[0] for i in ("synthetic", "real")]
            ax.bar(np.arange(2) + (j - (len(names) - 1) / 2) * w, vals, w, color=COLORS[n], edgecolor=SURFACE,
                   label=n)
        ax.axhline(1.0, color=INK2, linewidth=0.8, linestyle="--")
        ax.set_xticks([0, 1], ["synthetic twin", "real vLLM inputs"])
        ax.set_title(f"{ch} channel{'s' if ch > 1 else ''}, {world}", color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("Geomean bandwidth vs oracle baseline", color=INK2, fontsize=9)
    axes[0].legend(loc="upper left", frameon=False, fontsize=7.5)
    f.suptitle("B7c: real OLMoE block tables and routing (vLLM) vs synthetic twins, HBM3, seeds 21-23",
               x=0.01, ha="left", color=INK, fontsize=11)
    f.tight_layout()
    path = os.path.join(RES, "b7c_worlds.png")
    f.savefig(path, dpi=160)
    print(path)


if __name__ == "__main__":
    main()
