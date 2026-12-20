#!/usr/bin/env python3
"""B7b (plan step 2b): real decode kernels (NVBit captures of vLLM / OLMoE) in Ramulator.

  python plot_b7b.py   -> results/partB_proposal/b7b_real_kernels_nvbit/{summary.csv, b7b_per_trace.csv, b7b.png}

Traces (configs/b7b_*.yaml): FlashAttention split-KV (attn) and the two fused-MoE
GEMMs (moe13, moe2) of one real decode step, as captured (_order) and as real
per-CTA streams replayed 48 at a time in lock step (_ctas) / 2% drift (_ctas_dr02).
Oracle per trace and channel count: best baseline x 5 fixed policies.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import INK, INK2, SURFACE, load, res_dir, style, summarize
from plot_b4b import FIXED, gm

RES = res_dir("b7b")
BASE = {1: ["RoBaRaCoCh", "MOP4CLXOR"], 16: ["RoBaRaCoCh", "MOP4CLXOR", "RoBaRaCoCh.I256", "MOP4CLXOR.I256"]}
CONFIGS = {"best single baseline": ("MOP4CLXOR", "ClosedCAP4"), "prior art": ("MOP4CLXORX", "ClosedCAP4"),
           "proposal": ("KVX128", "Adaptive"), "proposal mapping only (CAP4)": ("KVX128", "ClosedCAP4")}
COLORS = {"best single baseline": "#d3d1c9", "prior art": "#8c8a83", "proposal": "#eb6834",
          "proposal mapping only (CAP4)": "#f4b49a"}


def main():
    df = load("b7b")
    summarize(df, ["trace_name", "channels", "mapper", "policy"]).to_csv(os.path.join(RES, "summary.csv"),
                                                                        index=False, float_format="%.4f")
    rows = []
    for ch in (1, 16):
        d = df[df.channels == ch]
        bw = d.pivot_table(index="trace_name", columns=["mapper", "policy"], values="bw_MBps") / 1e3
        hit = d.pivot_table(index="trace_name", columns=["mapper", "policy"], values="hit_rate")
        base = [(m, p) for m in BASE[ch] for p in FIXED]
        need = base + list(CONFIGS.values())
        missing = [c for c in need if c not in bw.columns]
        if missing or bw[need].isna().any().any():
            raise SystemExit(f"{ch} ch: results incomplete; missing {missing}")
        oracle = bw[base].max(axis=1)
        for t in bw.index:
            r = {"channels": ch, "trace": t, "oracle_cfg": "/".join(bw.loc[t, base].idxmax()), "oracle GBps": oracle[t]}
            for n, c in CONFIGS.items():
                r[n] = bw.loc[t, c] / oracle[t]
                r[n + " hit"] = hit.loc[t, c]
            rows.append(r)
    pt = pd.DataFrame(rows)
    pt.to_csv(os.path.join(RES, "b7b_per_trace.csv"), index=False, float_format="%.3f")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(pt.round(3).to_string(index=False))
    print()
    for ch in (1, 16):
        g = pt[pt.channels == ch]
        print(f"{ch} ch geomean vs oracle:", {n: round(gm(g[n]), 3) for n in CONFIGS},
              " proposal vs prior art:", round(gm(g["proposal"] / g["prior art"]), 3))
    fig(pt)


def fig(pt):
    f, axes = plt.subplots(1, 2, figsize=(14, 4.4), facecolor=SURFACE, sharey=True)
    for ax, ch in zip(axes, (1, 16)):
        style(ax)
        g = pt[pt.channels == ch].set_index("trace")
        w = 0.8 / len(COLORS)
        for j, n in enumerate(COLORS):
            ax.bar(np.arange(len(g)) + (j - (len(COLORS) - 1) / 2) * w, g[n], w, color=COLORS[n], edgecolor=SURFACE,
                   label=n)
        ax.axhline(1.0, color=INK2, linewidth=0.8, linestyle="--")
        ax.set_xticks(range(len(g)), [t[2:] for t in g.index], rotation=30, ha="right", fontsize=8)
        ax.set_title(f"{ch} channel{'s' if ch > 1 else ''}", color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("Bandwidth vs oracle baseline", color=INK2, fontsize=9)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    f.suptitle("B7b: real decode kernels (NVBit capture of vLLM / OLMoE-1B-7B) in Ramulator, HBM3",
               x=0.01, ha="left", color=INK, fontsize=11)
    f.tight_layout()
    path = os.path.join(RES, "b7b.png")
    f.savefig(path, dpi=160)
    print(path)


if __name__ == "__main__":
    main()
