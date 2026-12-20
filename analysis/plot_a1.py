#!/usr/bin/env python3
"""A1 figures and summary table from results/partA_characterisation/a1_chunked_random/results.csv.

  python plot_a1.py            -> results/partA_characterisation/a1_chunked_random/{a1_hitrate.png, a1_bandwidth.png, summary.csv}

Figure 1: row-buffer hit rate vs chunk size, one panel per row policy, one
line per mapper.
Figure 2: bandwidth vs chunk size, same layout.
Values are means over seeds; the summary table also has the std.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from common import res_dir  # noqa: E402

RES = res_dir("a1")

# Reference categorical palette, slots 1-3 in fixed order (light surface).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE = "#fcfcfb"
INK, INK2, GRID = "#1a1a19", "#5f5e58", "#e4e3df"

MAPPERS = ["RoBaRaCoCh", "ChRaBaRoCo", "MOP4CLXOR"]
POLICIES = ["Open", "Closed", "ClosedCAP4"]
PEAK_GBPS = 51.2  # one HBM3 channel


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def chunk_bytes(params):
    from_size = {"K": 1 << 10, "M": 1 << 20}
    c = str(json.loads(params)["chunk"]).upper()
    return int(c[:-1]) * from_size[c[-1]] if c[-1] in from_size else int(c)


def size_label(b):
    return f"{b >> 10}K" if b >= 1024 else str(b)


def summarize(df):
    df = df.assign(chunk=df.params.map(chunk_bytes))
    cols = ["hit_rate", "miss_rate", "conflict_rate", "acc_per_act", "bw_MBps", "avg_read_lat_cyc"]
    g = df.groupby(["chunk", "mapper", "policy"])[cols]
    out = g.mean().join(g.std().add_suffix("_std")).reset_index()
    out["n_seeds"] = g.size().values
    return out.sort_values(["policy", "mapper", "chunk"])


def fig_vs_chunk(s, col, scale, ylabel, title, fname, ylim=None, ref=None):
    fig, axes = plt.subplots(1, len(POLICIES), figsize=(12, 3.6), sharey=True, facecolor=SURFACE)
    chunks = sorted(s.chunk.unique())
    for ax, pol in zip(axes, POLICIES):
        style(ax)
        for m, color in zip(MAPPERS, SERIES):
            d = s[(s.policy == pol) & (s.mapper == m)].sort_values("chunk")
            ax.errorbar(d.chunk, d[col] * scale, yerr=d[col + "_std"] * scale, color=color, marker="o",
                        markersize=3.5, linewidth=1.6, capsize=2, label=m)
        if ref is not None:
            ax.axhline(ref, color=INK2, linestyle="--", linewidth=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(chunks, [size_label(c) for c in chunks], fontsize=7)
        ax.set_xlabel("Chunk size (bytes)", color=INK2, fontsize=9)
        ax.set_title(pol, color=INK, fontsize=10, loc="left")
        if ylim:
            ax.set_ylim(*ylim)
    axes[0].set_ylabel(ylabel, color=INK2, fontsize=9)
    axes[-1].legend(loc="upper right", bbox_to_anchor=(1.0, 1.2), ncol=3, frameon=False, fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, fname)
    fig.savefig(path, dpi=160)
    return path


def main():
    df = pd.read_csv(os.path.join(RES, "results.csv"))
    s = summarize(df)
    s.to_csv(os.path.join(RES, "summary.csv"), index=False, float_format="%.4f")
    print(fig_vs_chunk(s, "hit_rate", 100, "Row-buffer hit rate (%)",
                       "A1 (HBM3): hit rate vs chunk size", "a1_hitrate.png", ylim=(0, 100)))
    print(fig_vs_chunk(s, "bw_MBps", 1e-3, "Bandwidth (GB/s, one channel)",
                       "A1 (HBM3): bandwidth vs chunk size (dashed = channel peak)", "a1_bandwidth.png",
                       ylim=(0, PEAK_GBPS * 1.05), ref=PEAK_GBPS))
    pd.set_option("display.width", 160)
    view = s[["chunk", "mapper", "policy", "hit_rate", "conflict_rate", "acc_per_act", "bw_MBps", "bw_MBps_std"]]
    print(view.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
