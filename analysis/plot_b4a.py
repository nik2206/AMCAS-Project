#!/usr/bin/env python3
"""B4a: does lock-step aliasing survive jitter and real expert sizes?

  python plot_b4a.py   -> results/partB_proposal/b4a_lockstep_drift_check/{summary.csv, b4a_per_trace.csv, b4a_levels.csv,
                                       b4a_jitter.png, b4a_levels.png}

Each trace of configs/b4a.yaml is one of the 8 multi-stream B2 traces (or a
real-expert-size MoE trace) at one jitter level, given by its name suffix.
References, per trace and jitter level (as in B2):
  oracle baseline       the best Ramulator mapper x fixed policy for that trace
  best single baseline  MOP4CLXOR + ClosedCAP4, the B2 choice (kept fixed here, since
                        B4a has only multi-stream traces)
Compared: prior art MOP4CLXORX + ClosedCAP4 (the B2 control), MOP4CLXORX +
Adaptive, the proposal KVX128 + Adaptive, and KVX128 + Adaptive2_16.
Bandwidths are seed means; geomeans are over the 8 base traces of each level.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import INK, INK2, PEAK_GBPS, SURFACE, load, res_dir, style, summarize

RES = res_dir("b4a")
BASE_MAPPERS = ["RoBaRaCoCh", "MOP4CLXOR"]
FIXED = ["Open", "Closed", "ClosedCAP4", "ClosedCAP8", "ClosedCAP16"]
LEVELS = [("", "none"), ("_sk4K", "skew 4K"), ("_sk64K", "skew 64K"), ("_dr02", "drift 2%"), ("_dr10", "drift 10%")]
BEST_SINGLE = ("MOP4CLXOR", "ClosedCAP4")
CONFIGS = {  # name -> (mapper, policy)
    "best single baseline": BEST_SINGLE,
    "prior art (MOP4CLXORX+CAP4)": ("MOP4CLXORX", "ClosedCAP4"),
    "prior art + Adaptive": ("MOP4CLXORX", "Adaptive"),
    "proposal (KVX128+Adaptive)": ("KVX128", "Adaptive"),
    "KVX128+Adaptive2_16": ("KVX128", "Adaptive2_16"),
}
GREY, GREY2, ORANGE, BLUE = "#b4b2a9", "#5f5e58", "#eb6834", "#2a78d6"
LINES = [("oracle", INK, "--", "oracle baseline"), ("best single baseline", GREY, "-", "best single baseline"),
         ("prior art (MOP4CLXORX+CAP4)", GREY2, "-", "prior art (MOP4CLXORX+CAP4)"),
         ("proposal (KVX128+Adaptive)", ORANGE, "-", "proposal (KVX128+Adaptive)")]


def gm(x):
    return float(np.exp(np.log(np.asarray(x, dtype=float)).mean()))


def split_level(name):
    """'a3_B16_whole_sk4K' -> ('a3_B16_whole', 'skew 4K')."""
    for suf, label in LEVELS[1:]:
        if name.endswith(suf):
            return name[: -len(suf)], label
    return name, "none"


def main():
    df = load("b4a")
    summarize(df, ["trace_name", "mapper", "policy"]).to_csv(os.path.join(RES, "summary.csv"), index=False,
                                                            float_format="%.4f")
    bw = df.pivot_table(index="trace_name", columns=["mapper", "policy"], values="bw_MBps") / 1e3
    hit = df.pivot_table(index="trace_name", columns=["mapper", "policy"], values="hit_rate")
    base_cols = [(m, p) for m in BASE_MAPPERS for p in FIXED if (m, p) in bw.columns]

    rows = []
    for t in bw.index:
        base, level = split_level(t)
        r = {"base": base, "level": level, "trace": t, "oracle": bw.loc[t, base_cols].max(),
             "oracle_cfg": "/".join(bw.loc[t, base_cols].idxmax())}
        for name, c in CONFIGS.items():
            r[name] = bw.loc[t, c] if c in bw.columns else np.nan
        r["proposal hit"] = hit.loc[t, CONFIGS["proposal (KVX128+Adaptive)"]]
        r["best single hit"] = hit.loc[t, BEST_SINGLE]
        rows.append(r)
    pt = pd.DataFrame(rows)
    order = {lab: i for i, (_, lab) in enumerate(LEVELS)}
    pt = pt.sort_values(["base", "level"], key=lambda s: s.map(order) if s.name == "level" else s)
    pt.to_csv(os.path.join(RES, "b4a_per_trace.csv"), index=False, float_format="%.3f")

    # Per level: geomean over the base traces that have every level (the 8 B2 traces).
    full = [b for b, g in pt.groupby("base") if set(g.level) == set(order)]
    lv = []
    none = pt[pt.level == "none"].set_index("base").loc[full]
    for _, label in LEVELS:
        d = pt[pt.level == label].set_index("base").loc[full]
        r = {"level": label, "oracle GBps (geomean)": gm(d.oracle),
             "oracle vs no jitter": gm(d.oracle / none.oracle)}
        for name in CONFIGS:
            r[f"{name} vs oracle"] = gm(d[name] / d.oracle)
        r["proposal vs prior art"] = gm(d["proposal (KVX128+Adaptive)"] / d["prior art (MOP4CLXORX+CAP4)"])
        lv.append(r)
    levels = pd.DataFrame(lv)
    levels.to_csv(os.path.join(RES, "b4a_levels.csv"), index=False, float_format="%.3f")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(levels.round(3).to_string(index=False))
    print()
    show = ["trace", "oracle_cfg", "oracle"] + list(CONFIGS) + ["proposal hit", "best single hit"]
    print(pt[show].round(3).to_string(index=False))

    fig_jitter(pt, full)
    fig_levels(levels)


def fig_jitter(pt, full):
    bases = full + sorted(set(pt.base) - set(full))
    ncol = 4
    nrow = -(-len(bases) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 3.0 * nrow + 0.8), sharey=True, facecolor=SURFACE)
    axes = axes.ravel()
    for ax, b in zip(axes, bases):
        style(ax, grid="y")
        d = pt[pt.base == b]
        x = np.arange(len(d))
        for col, color, ls, label in LINES:
            ax.plot(x, d[col], color=color, linestyle=ls, marker="o", markersize=3.5, linewidth=1.6, label=label)
        ax.set_xticks(x, d.level, fontsize=7, rotation=30)
        ax.set_ylim(0, PEAK_GBPS)
        ax.set_title(b, color=INK, fontsize=9, loc="left")
    for ax in axes[len(bases):]:
        ax.set_visible(False)
    for ax in axes[::ncol]:
        ax.set_ylabel("Bandwidth (GB/s)", color=INK2, fontsize=8)
    axes[0].legend(loc="lower left", frameon=False, fontsize=7)
    fig.suptitle("B4a (HBM3, seeds 0-2): bandwidth as concurrent streams drift out of lock step",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, "b4a_jitter.png")
    fig.savefig(path, dpi=160)
    print(path)


def fig_levels(levels):
    names = ["best single baseline", "prior art (MOP4CLXORX+CAP4)", "proposal (KVX128+Adaptive)"]
    colors = [GREY, GREY2, ORANGE]
    fig, ax = plt.subplots(figsize=(9, 4), facecolor=SURFACE)
    style(ax)
    w = 0.8 / len(names)
    x = np.arange(len(levels))
    for j, (n, c) in enumerate(zip(names, colors)):
        ax.bar(x + (j - (len(names) - 1) / 2) * w, levels[f"{n} vs oracle"], w, color=c, edgecolor=SURFACE,
               linewidth=1, label=n)
    ax.axhline(1.0, color=INK2, linewidth=0.8, linestyle="--")
    ax.set_xticks(x, levels.level)
    ax.set_ylabel("Geomean bandwidth vs oracle baseline", color=INK2, fontsize=9)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    fig.suptitle("B4a: speedup over the per-trace oracle baseline at each jitter level (8 multi-stream traces)",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, "b4a_levels.png")
    fig.savefig(path, dpi=160)
    print(path)


if __name__ == "__main__":
    main()
