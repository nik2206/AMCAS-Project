#!/usr/bin/env python3
"""A0 figures and summary table from results/partA_characterisation/a0_sanity_controls/results.csv.

  python plot_a0.py            -> results/partA_characterisation/a0_sanity_controls/{a0_rowbuffer.png, a0_bandwidth.png, summary.csv}

Figure 1: row-buffer outcome breakdown (hit / miss / conflict), one panel per
trace, one stacked bar per mapper x policy.
Figure 2: bandwidth per mapper x policy, one panel per trace.
Values are means over seeds; the summary table also has the std.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from common import res_dir  # noqa: E402

RES = res_dir("a0")

# Reference categorical palette, slots 1-3 in fixed order (light surface).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE = "#fcfcfb"
INK, INK2, GRID = "#1a1a19", "#5f5e58", "#e4e3df"

TRACES = ["seq", "rand"]
MAPPERS = ["RoBaRaCoCh", "ChRaBaRoCo", "MOP4CLXOR"]
POLICIES = ["Open", "Closed", "ClosedCAP4"]


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def summarize(df):
    cols = ["hit_rate", "miss_rate", "conflict_rate", "acc_per_act", "bw_MBps", "avg_read_lat_cyc"]
    g = df.groupby(["trace_name", "mapper", "policy"])[cols]
    out = g.mean().join(g.std().add_suffix("_std")).reset_index()
    out["n_seeds"] = g.size().values
    return out


def bar_positions():
    """x positions: mappers as groups of three policy bars, with a gap between groups."""
    xs, labels = [], []
    for i, m in enumerate(MAPPERS):
        for j, p in enumerate(POLICIES):
            xs.append(i * (len(POLICIES) + 1) + j)
            labels.append(p)
    return xs, labels


def fig_rowbuffer(s):
    xs, labels = bar_positions()
    fig, axes = plt.subplots(1, len(TRACES), figsize=(11, 3.8), sharey=True, facecolor=SURFACE)
    parts = [("hit_rate", "Hit"), ("miss_rate", "Miss"), ("conflict_rate", "Conflict")]
    for ax, tr in zip(axes, TRACES):
        style(ax)
        d = s[s.trace_name == tr].set_index(["mapper", "policy"])
        bottom = [0.0] * len(xs)
        for (col, name), color in zip(parts, SERIES):
            vals = [d.loc[(m, p), col] * 100 if (m, p) in d.index else 0 for m in MAPPERS for p in POLICIES]
            # White edge = the 2px surface gap between stacked segments.
            ax.bar(xs, vals, 0.8, bottom=bottom, color=color, edgecolor=SURFACE, linewidth=1.5, label=name)
            bottom = [b + v for b, v in zip(bottom, vals)]
        short = {"Open": "Open", "Closed": "Closed", "ClosedCAP4": "CAP4"}
        ax.set_xticks(xs, [short[l] for l in labels])
        for i, m in enumerate(MAPPERS):
            ax.text(i * (len(POLICIES) + 1) + 1, -16, m, ha="center", va="top", color=INK, fontsize=9)
        ax.set_title(f"{tr} trace", color=INK, fontsize=10, loc="left")
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Share of DRAM accesses (%)", color=INK2, fontsize=9)
    axes[-1].legend(loc="upper right", bbox_to_anchor=(1.0, 1.18), ncol=3, frameon=False, fontsize=8)
    fig.suptitle("A0 (HBM3): row-buffer outcomes by mapper and row policy", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.2)
    path = os.path.join(RES, "a0_rowbuffer.png")
    fig.savefig(path, dpi=160)
    return path


def fig_bandwidth(s):
    xs, labels = bar_positions()
    fig, axes = plt.subplots(1, len(TRACES), figsize=(11, 3.6), sharey=True, facecolor=SURFACE)
    for ax, tr in zip(axes, TRACES):
        style(ax)
        d = s[s.trace_name == tr].set_index(["mapper", "policy"])
        for j, (p, color) in enumerate(zip(POLICIES, SERIES)):
            pts = [(xs[i * len(POLICIES) + j], d.loc[(m, p), "bw_MBps"] / 1000, d.loc[(m, p), "bw_MBps_std"] / 1000)
                   for i, m in enumerate(MAPPERS) if (m, p) in d.index]
            if pts:
                x, y, e = zip(*pts)
                ax.bar(x, y, 0.8, color=color, edgecolor=SURFACE, linewidth=1.5, label=p,
                       yerr=e, error_kw=dict(ecolor=INK2, elinewidth=0.8, capsize=2))
        ax.set_xticks([i * (len(POLICIES) + 1) + 1 for i in range(len(MAPPERS))], MAPPERS)
        ax.set_title(f"{tr} trace", color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("Bandwidth (GB/s, one channel)", color=INK2, fontsize=9)
    axes[-1].legend(loc="upper right", bbox_to_anchor=(1.0, 1.18), ncol=3, frameon=False, fontsize=8)
    fig.suptitle("A0 (HBM3): achieved bandwidth", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, "a0_bandwidth.png")
    fig.savefig(path, dpi=160)
    return path


def main():
    df = pd.read_csv(os.path.join(RES, "results.csv"))
    s = summarize(df)
    s.to_csv(os.path.join(RES, "summary.csv"), index=False, float_format="%.4f")
    print(fig_rowbuffer(s))
    print(fig_bandwidth(s))
    pd.set_option("display.width", 160)
    view = s[["trace_name", "mapper", "policy", "hit_rate", "miss_rate", "conflict_rate", "acc_per_act", "bw_MBps", "bw_MBps_std"]]
    print(view.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
