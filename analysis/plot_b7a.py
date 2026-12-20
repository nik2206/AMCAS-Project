#!/usr/bin/env python3
"""B7a: lock-step aliasing on the real GB10 (bench/aliasing.cu).

  python plot_b7a.py [results/partB_proposal/b7a_gb10_lockstep_bench/results.csv]
      -> results/partB_proposal/b7a_gb10_lockstep_bench/{b7a_summary.csv, b7a_bandwidth.png, b7a_timing.png}

Per config (streams x buffer x unroll) and mode: median bandwidth over reps.
  aligned / shifted, aligned / rotated   < 1 means lock-step aliasing costs
                                         bandwidth on this memory system
Timing columns (aligned mode, median over reps) say how in-step concurrent
CTAs are, in the units of traces/gen_trace.py: start skew in bytes
(--skew-bytes) and speed spread d (--drift), plus the p10-p90 spread of CTA
progress in bytes during the run. Compare with the B4a levels: skew 4K / 64K,
drift 2% / 10%.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import INK, INK2, SURFACE, res_dir, style

RES = res_dir("b7a")
MODES = ["aligned", "shifted", "rotated", "gridstride"]
COLORS = {"aligned": "#eb6834", "shifted": "#2a78d6", "rotated": "#1baf7a", "gridstride": "#b4b2a9"}
KEY = ["streams", "buf_bytes", "unroll", "step_bytes"]
TIMING = ["start_skew_p50_B", "start_skew_p90_B", "drift_d", "pos_spread_p10_p90_B"]


def size(b):
    b = int(b)
    return f"{b >> 20}M" if b >= 1 << 20 else f"{b >> 10}K"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, "results.csv")
    df = pd.read_csv(path)
    med = df.groupby(KEY + ["mode"])[["GBps"] + TIMING].median().reset_index()
    bw = med.pivot_table(index=KEY, columns="mode", values="GBps")
    spread = df.groupby(KEY + ["mode"]).GBps.agg(lambda x: (x.max() - x.min()) / x.median()).unstack("mode")
    out = bw.add_suffix(" GBps")
    for m in ("shifted", "rotated", "gridstride"):
        if m in bw and "aligned" in bw:
            out[f"aligned / {m}"] = bw["aligned"] / bw[m]
    out["aligned rep range"] = spread.get("aligned")
    t = med[med["mode"] == "aligned"].set_index(KEY)[TIMING]
    out = out.join(t.add_prefix("aligned "))
    out = out.reset_index()
    out.to_csv(os.path.join(RES, "b7a_summary.csv"), index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(out.round(3).to_string(index=False))
    fig_bandwidth(med)
    fig_timing(med)


def fig_bandwidth(med):
    panels = med[["buf_bytes", "unroll", "step_bytes"]].drop_duplicates().sort_values(["unroll", "buf_bytes"])
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.6), facecolor=SURFACE, sharey=True, squeeze=False)
    for ax, (_, p) in zip(axes[0], panels.iterrows()):
        style(ax)
        d = med[(med.buf_bytes == p.buf_bytes) & (med.unroll == p.unroll)]
        for m in MODES:
            dm = d[d["mode"] == m].sort_values("streams")
            if len(dm):
                ax.plot(dm.streams, dm.GBps, marker="o", markersize=3.5, color=COLORS[m], label=m)
        ax.set_xscale("log", base=2)
        ax.set_title(f"buffer {size(p.buf_bytes)}, step {size(p.step_bytes)}", color=INK, fontsize=9, loc="left")
        ax.set_xlabel("concurrent streams (CTAs)", color=INK2, fontsize=8)
    axes[0][0].set_ylabel("Read bandwidth (GB/s, median of reps)", color=INK2, fontsize=8)
    axes[0][0].legend(frameon=False, fontsize=7.5)
    fig.suptitle("B7a (GB10, LPDDR5X): aligned (lock-step) vs shifted / rotated streams", x=0.01, ha="left",
                 color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, "b7a_bandwidth.png")
    fig.savefig(path, dpi=160)
    print(path)


def fig_timing(med):
    d = med[med["mode"] == "aligned"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), facecolor=SURFACE)
    for ax, col, label, refs in [
        (axes[0], "pos_spread_p10_p90_B", "CTA progress spread, p10-p90 (bytes)", [(4096, "4K"), (65536, "64K")]),
        (axes[1], "drift_d", "speed spread d (uniform [1-d, 1+d])", [(0.02, "2%"), (0.10, "10%")]),
    ]:
        style(ax)
        for (buf, u), g in d.groupby(["buf_bytes", "unroll"]):
            g = g.sort_values("streams")
            ax.plot(g.streams, g[col], marker="o", markersize=3.5, label=f"buf {size(buf)}, unroll {u}")
        for v, name in refs:
            ax.axhline(v, color=INK2, linewidth=0.8, linestyle="--")
            ax.text(d.streams.min(), v, f" B4a {name}", color=INK2, fontsize=7, va="bottom")
        ax.set_xscale("log", base=2)
        if col.endswith("_B"):
            ax.set_yscale("log")
        ax.set_xlabel("concurrent streams (CTAs)", color=INK2, fontsize=8)
        ax.set_title(label, color=INK, fontsize=9, loc="left")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("B7a: how in-step concurrent CTAs are on the GB10 (aligned mode)", x=0.01, ha="left", color=INK,
                 fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, "b7a_timing.png")
    fig.savefig(path, dpi=160)
    print(path)


if __name__ == "__main__":
    main()
