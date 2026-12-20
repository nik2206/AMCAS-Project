#!/usr/bin/env python3
"""A4 figures and summary table from results/partA_characterisation/a4_moe_expert_fetch/results.csv.

  python plot_a4.py            -> results/partA_characterisation/a4_moe_expert_fetch/{a4_heatmap.png, a4_vs_tokens.png, summary.csv}

Figure 1: hit rate and bandwidth for every trace (expert shape x tokens per
step x routing) against every mapper x policy.
Figure 2: bandwidth vs tokens per step, rows = Open / ClosedCAP4, one column per
expert shape; solid = uniform routing, dashed = Zipf.
Values are means over seeds; the summary table also has the std.
"""
import os

import matplotlib.pyplot as plt
import pandas as pd

from common import INK, INK2, MAPPERS, PEAK_GBPS, SERIES, SURFACE, load, res_dir, style, summarize, table_heatmaps

RES = res_dir("a4")
KEYS = ["experts", "top_k", "tokens", "routing"]
TOKENS = [1, 4, 16, 64]


def fig_vs_tokens(s, policies=("Open", "ClosedCAP4")):
    shapes = s[["experts", "top_k"]].drop_duplicates().sort_values("experts").values.tolist()
    fig, axes = plt.subplots(len(policies), len(shapes), figsize=(11, 6.4), sharex=True, sharey=True,
                             facecolor=SURFACE)
    for r, pol in enumerate(policies):
        for c, (e, k) in enumerate(shapes):
            ax = axes[r, c]
            style(ax, grid="both")
            for m, color in zip(MAPPERS, SERIES):
                for rt, ls in (("uniform", "-"), ("zipf", "--")):
                    d = s[(s.experts == e) & (s.routing == rt) & (s.mapper == m) & (s.policy == pol)].sort_values("tokens")
                    ax.errorbar(d.tokens, d.bw_MBps / 1000, yerr=d.bw_MBps_std / 1000, color=color, linestyle=ls,
                                marker="o", markersize=3.5, linewidth=1.6, capsize=2, label=f"{m} ({rt})")
            ax.set_xscale("log", base=2)
            ax.set_xticks(TOKENS, [str(t) for t in TOKENS])
            ax.set_ylim(0, PEAK_GBPS * 1.05)
            ax.set_title(f"{pol}: {e} experts, top-{k} ({256 // e} MB each)", color=INK, fontsize=10, loc="left")
            if r == len(policies) - 1:
                ax.set_xlabel("Tokens routed per step", color=INK2, fontsize=9)
            if c == 0:
                ax.set_ylabel("Bandwidth (GB/s)", color=INK2, fontsize=9)
    axes[0, -1].legend(loc="upper right", bbox_to_anchor=(1.0, 1.42), ncol=3, frameon=False, fontsize=7.5)
    fig.suptitle("A4 (HBM3): MoE expert fetch", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, "a4_vs_tokens.png")
    fig.savefig(path, dpi=160)
    return path


def main():
    s = summarize(load("a4"), KEYS + ["mapper", "policy"]).sort_values(KEYS + ["mapper", "policy"])
    s.to_csv(os.path.join(RES, "summary.csv"), index=False, float_format="%.4f")
    print(table_heatmaps(s, KEYS, lambda r: f"E{r[0]} top-{r[1]} T={r[2]} {r[3]}",
                         "A4 (HBM3): MoE expert-weight fetch", os.path.join(RES, "a4_heatmap.png")))
    print(fig_vs_tokens(s))
    pd.set_option("display.width", 200)
    print(s[KEYS + ["mapper", "policy", "hit_rate", "conflict_rate", "bw_MBps", "bw_MBps_std"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
