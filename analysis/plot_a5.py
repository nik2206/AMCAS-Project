#!/usr/bin/env python3
"""A5 figures and summary table from results/partA_characterisation/a5_mixed_moe_decode_step/results.csv.

  python plot_a5.py            -> results/partA_characterisation/a5_mixed_moe_decode_step/{a5_heatmap.png, a5_modes.png, summary.csv}

Figure 1: hit rate and bandwidth for every trace (mode x batch x context x
interleave) against every mapper x policy.
Figure 2: serial vs overlapped phases, bandwidth of each mapper under its best
policy, one panel per trace shape.
Values are means over seeds; the summary table also has the std.
"""
import os

import matplotlib.pyplot as plt
import pandas as pd

from common import INK, INK2, MAPPERS, PEAK_GBPS, SERIES, SURFACE, load, res_dir, style, summarize, table_heatmaps

RES = res_dir("a5")
KEYS = ["mode", "batch", "seq_len", "interleave_bytes"]
MODES = ["serial", "overlap"]


def shape_label(b, sl, il):
    return f"B={b}, ctx {sl * 32 // 1024}K" + ("" if il == 1024 else f", {il} B il.")


def fig_modes(s):
    best = s.loc[s.groupby(KEYS + ["mapper"]).bw_MBps.idxmax()]
    shapes = best[["batch", "seq_len", "interleave_bytes"]].drop_duplicates()
    shapes = shapes.sort_values(["interleave_bytes", "seq_len", "batch"], ascending=[False, True, True]).values.tolist()
    fig, axes = plt.subplots(1, len(shapes), figsize=(13, 3.8), sharey=True, facecolor=SURFACE)
    for ax, (b, sl, il) in zip(axes, shapes):
        style(ax)
        d = best[(best.batch == b) & (best.seq_len == sl) & (best.interleave_bytes == il)].set_index(["mode", "mapper"])
        for j, (m, color) in enumerate(zip(MAPPERS, SERIES)):
            x = [i * (len(MAPPERS) + 1) + j for i in range(len(MODES))]
            y = [d.loc[(mo, m), "bw_MBps"] / 1000 for mo in MODES]
            ax.bar(x, y, 0.8, color=color, edgecolor=SURFACE, linewidth=1.5, label=m)
            for xi, mo in zip(x, MODES):
                ax.text(xi, d.loc[(mo, m), "bw_MBps"] / 1000 + 0.6, d.loc[(mo, m), "policy"].replace("Closed", "C")
                        .replace("CAP4", "AP4"), ha="center", fontsize=6, color=INK2, rotation=90)
        ax.set_xticks([i * (len(MAPPERS) + 1) + 1 for i in range(len(MODES))], MODES)
        ax.set_ylim(0, PEAK_GBPS * 1.05)
        ax.set_title(shape_label(b, sl, il), color=INK, fontsize=9, loc="left")
    axes[0].set_ylabel("Bandwidth (GB/s), best policy", color=INK2, fontsize=9)
    axes[-1].legend(loc="upper right", bbox_to_anchor=(1.0, 1.25), ncol=3, frameon=False, fontsize=8)
    fig.suptitle("A5 (HBM3): mixed MoE decode step, serial vs overlapped phases (label = best policy)",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.76, bottom=0.1, wspace=0.12)
    path = os.path.join(RES, "a5_modes.png")
    fig.savefig(path, dpi=160)
    return path


def main():
    df = load("a5")
    df["interleave_bytes"] = df.interleave_bytes.fillna(1024).astype(int)
    s = summarize(df, KEYS + ["mapper", "policy"])
    s["mode"] = pd.Categorical(s["mode"], MODES)
    s = s.sort_values(["mode", "interleave_bytes", "seq_len", "batch", "mapper", "policy"],
                      ascending=[True, False, True, True, True, True])
    s["mode"] = s["mode"].astype(str)
    s.to_csv(os.path.join(RES, "summary.csv"), index=False, float_format="%.4f")
    print(table_heatmaps(s, KEYS, lambda r: f"{r[0]} {shape_label(r[1], r[2], r[3])}",
                         "A5 (HBM3): mixed MoE decode step", os.path.join(RES, "a5_heatmap.png")))
    print(fig_modes(s))
    pd.set_option("display.width", 200)
    print(s[KEYS + ["mapper", "policy", "hit_rate", "conflict_rate", "bw_MBps", "bw_MBps_std"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
