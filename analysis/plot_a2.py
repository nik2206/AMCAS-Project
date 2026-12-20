#!/usr/bin/env python3
"""A2 figures and summary table from results/partA_characterisation/a2_kv_single_sequence/results.csv.

  python plot_a2.py            -> results/partA_characterisation/a2_kv_single_sequence/{a2_heatmap.png, a2_order.png, summary.csv}

Figure 1: hit rate and bandwidth for every trace (block size x allocation x
read order) against every mapper x policy.
Figure 2: whole-block vs per-head reads, bandwidth per mapper (block 16,
scattered, best policy per mapper).
Values are means over seeds; the summary table also has the std.
"""
import os

import matplotlib.pyplot as plt
import pandas as pd

from common import MAPPERS, POLICIES, SERIES, SURFACE, INK, INK2, load, res_dir, style, summarize, table_heatmaps

RES = res_dir("a2")
KEYS = ["block_size", "alloc", "order"]
ALLOCS = ["contiguous", "fragmented", "scattered"]
ORDERS = ["whole", "per_head"]


def fig_order(s):
    """Bandwidth of whole vs per-head reads for each mapper x policy (block 16, scattered)."""
    d = s[(s.block_size == 16) & (s.alloc == "scattered")].set_index(["order", "mapper", "policy"])
    fig, axes = plt.subplots(1, len(ORDERS), figsize=(11, 3.6), sharey=True, facecolor=SURFACE)
    for ax, o in zip(axes, ORDERS):
        style(ax)
        for j, (p, color) in enumerate(zip(POLICIES, SERIES)):
            x = [i * (len(POLICIES) + 1) + j for i in range(len(MAPPERS))]
            y = [d.loc[(o, m, p), "bw_MBps"] / 1000 for m in MAPPERS]
            e = [d.loc[(o, m, p), "bw_MBps_std"] / 1000 for m in MAPPERS]
            ax.bar(x, y, 0.8, color=color, edgecolor=SURFACE, linewidth=1.5, label=p,
                   yerr=e, error_kw=dict(ecolor=INK2, elinewidth=0.8, capsize=2))
        ax.set_xticks([i * (len(POLICIES) + 1) + 1 for i in range(len(MAPPERS))], MAPPERS)
        ax.set_title({"whole": "whole-block reads", "per_head": "per-head reads (256 B at 2 KB stride)"}[o],
                     color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("Bandwidth (GB/s, one channel)", color=INK2, fontsize=9)
    axes[-1].legend(loc="upper right", bbox_to_anchor=(1.0, 1.18), ncol=3, frameon=False, fontsize=8)
    fig.suptitle("A2 (HBM3): KV read order, block 16, scattered allocation", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, "a2_order.png")
    fig.savefig(path, dpi=160)
    return path


def main():
    s = summarize(load("a2"), KEYS + ["mapper", "policy"])
    s["alloc"] = pd.Categorical(s.alloc, ALLOCS)
    s["order"] = pd.Categorical(s.order, ORDERS)
    s = s.sort_values(["order", "alloc", "block_size", "mapper", "policy"])
    s.to_csv(os.path.join(RES, "summary.csv"), index=False, float_format="%.4f")
    s["alloc"], s["order"] = s.alloc.astype(str), s.order.astype(str)
    print(table_heatmaps(s, KEYS, lambda r: f"B{r[0]} {r[1]} {r[2]}",
                         "A2 (HBM3): single-sequence paged KV read", os.path.join(RES, "a2_heatmap.png")))
    print(fig_order(s))
    pd.set_option("display.width", 200)
    view = s[KEYS + ["mapper", "policy", "hit_rate", "conflict_rate", "bw_MBps", "bw_MBps_std"]]
    print(view.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
