#!/usr/bin/env python3
"""B5: the comparison on LPDDR5 and DDR5 (one channel each), seeds 12-14.

  python plot_b5.py   -> results/partB_proposal/b5_lpddr5_ddr5/{summary.csv, b5_per_trace.csv, b5_worlds.csv, b5_worlds.png}

Per DRAM, the same definitions as B4b-B4d: oracle = best RoBaRaCoCh / MOP4CLXOR x
fixed policy per trace; best single = MOP4CLXOR + CAP4; worlds lock step (25),
lock step MS (16), drift 2% (16). RA128<s> was only simulated on traces with
weight regions; elsewhere it maps exactly as KVX128<s> and those cells are taken
from KVX128<s> (Adaptive).
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import INK, INK2, SURFACE, load, res_dir, style, summarize
from plot_b4b import BASE_MAPPERS, CLASSES, DRIFT, FIXED, base_of, cls_of, gm

RES = res_dir("b5")
DRAMS = {"lpddr5": 12.8, "ddr5": 19.2}  # peak GB/s of one channel
CONFIGS = {
    "best single baseline": ("MOP4CLXOR", "ClosedCAP4"),
    "prior art v1": ("MOP4CLXORX", "ClosedCAP4"),
    "proposal v1": ("KVX128", "Adaptive"),
    "proposal v1 mapping only (CAP4)": ("KVX128", "ClosedCAP4"),
    "proposal v3": ("KVX128H", "Adaptive"),
    "region-aware v1": ("RA128", "Adaptive"),
    "region-aware v3": ("RA128H", "Adaptive"),
}
COLORS = {"best single baseline": "#d3d1c9", "prior art v1": "#8c8a83", "proposal v1": "#f4b49a",
          "proposal v3": "#eb6834", "region-aware v1": "#9ec5f4", "region-aware v3": "#2a78d6"}


def analyse(df, dram):
    d = df[df.dram == dram]
    has_ra = set(d.loc[d.mapper.str.startswith("RA128"), "trace_name"])
    fill = []
    for s in ("", "H"):
        f = d[(d.mapper == f"KVX128{s}") & (d.policy == "Adaptive") & ~d.trace_name.isin(has_ra)].copy()
        f["mapper"] = f"RA128{s}"
        fill.append(f)
    d = pd.concat([d] + fill, ignore_index=True)
    seed_bw = d.pivot_table(index=["trace_name", "seed"], columns=["mapper", "policy"], values="bw_MBps") / 1e3
    bw = seed_bw.groupby(level=0).mean()
    base_cols = [(m, p) for m in BASE_MAPPERS for p in FIXED]
    need = list(CONFIGS.values()) + base_cols
    missing = [c for c in need if c not in bw.columns]
    if missing or bw[[c for c in need if c in bw.columns]].isna().any().any():
        raise SystemExit(f"{dram}: results incomplete (sweep not finished?); missing {missing}")
    oracle = bw[base_cols].max(axis=1)
    oracle_col = bw[base_cols].idxmax(axis=1)
    seed_oracle = pd.Series([seed_bw.loc[(t, s), oracle_col[t]] for t, s in seed_bw.index], index=seed_bw.index)
    seed_ratio = seed_bw.div(seed_oracle, axis=0)
    traces = sorted(bw.index, key=lambda t: (t.endswith(DRIFT), t.split("_", 1)[0], t))
    rows = []
    for t in traces:
        r = {"dram": dram, "trace": t, "world": "drift 2%" if t.endswith(DRIFT) else "lock step",
             "class": cls_of(t), "oracle_cfg": "/".join(oracle_col[t]), "oracle": oracle[t]}
        for name, c in CONFIGS.items():
            r[name] = bw.loc[t, c]
        rows.append(r)
    multi = [t for t in traces if t.endswith(DRIFT)]
    worlds = {"lock step": [t for t in traces if not t.endswith(DRIFT)],
              "lock step MS": [base_of(t) for t in multi], "drift 2%": multi}
    wrows = []
    for w, ts in worlds.items():
        for name, c in [("oracle baseline", None)] + list(CONFIGS.items()):
            series = oracle if c is None else bw[c]
            r = {"dram": dram, "world": w, "config": name, "geomean GBps": gm(series[ts]),
                 "% of peak": 100 * gm(series[ts]) / DRAMS[dram]}
            for _, cl in CLASSES + [("all", "all")]:
                idx = [t for t in ts if cl == "all" or cls_of(t) == cl]
                r[cl] = gm(series[idx] / oracle[idx]) if idx else np.nan
            r["vs best single"] = gm(series[ts] / bw.loc[ts, CONFIGS["best single baseline"]])
            r["vs prior art v1"] = gm(series[ts] / bw.loc[ts, CONFIGS["prior art v1"]])
            ratio = series[ts] / oracle[ts]
            r["worst trace"], r["worst trace ratio"] = ratio.idxmin(), float(ratio.min())
            if c is not None:
                r["worst seed ratio"] = float(seed_ratio.loc[ts, c].min())
            r["traces below oracle"] = int((ratio < 0.99).sum())
            wrows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(wrows)


def main():
    df = load("b5")
    summarize(df, ["dram", "trace_name", "mapper", "policy"]).to_csv(os.path.join(RES, "summary.csv"), index=False,
                                                                    float_format="%.4f")
    pts, wts = zip(*(analyse(df, d) for d in DRAMS))
    pt, wt = pd.concat(pts), pd.concat(wts)
    pt.to_csv(os.path.join(RES, "b5_per_trace.csv"), index=False, float_format="%.3f")
    wt.to_csv(os.path.join(RES, "b5_worlds.csv"), index=False, float_format="%.3f")
    pd.set_option("display.width", 280)
    pd.set_option("display.max_columns", 40)
    show = ["dram", "world", "config", "geomean GBps", "% of peak"] + [cl for _, cl in CLASSES] + \
           ["all", "vs best single", "vs prior art v1", "worst seed ratio", "traces below oracle"]
    print(wt[show].round(3).to_string(index=False))
    fig(wt)


def fig(wt):
    names = list(COLORS)
    cls = [cl for _, cl in CLASSES] + ["all"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.4), facecolor=SURFACE, sharey=True)
    for i, dram in enumerate(DRAMS):
        for j, world in enumerate(["lock step", "drift 2%"]):
            ax = axes[i][j]
            style(ax)
            d = wt[(wt.dram == dram) & (wt.world == world)].set_index("config")
            keep = [c for c in cls if np.isfinite(d.loc["best single baseline", c])]
            w = 0.8 / len(names)
            for k, n in enumerate(names):
                xs = np.arange(len(keep)) + (k - (len(names) - 1) / 2) * w
                ax.bar(xs, [d.loc[n, c] for c in keep], w, color=COLORS[n], edgecolor=SURFACE, linewidth=1, label=n)
            ax.axhline(1.0, color=INK2, linewidth=0.8, linestyle="--")
            ax.set_xticks(range(len(keep)), keep, fontsize=8)
            ax.set_title(f"{dram.upper()}, {world}", color=INK, fontsize=10, loc="left")
        axes[i][0].set_ylabel("Geomean bandwidth vs oracle", color=INK2, fontsize=9)
    axes[0][0].legend(loc="upper left", frameon=False, fontsize=7.5, ncol=2)
    fig.suptitle("B5 (LPDDR5 / DDR5, one channel, seeds 12-14): does the idea carry over from HBM3?",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, "b5_worlds.png")
    fig.savefig(path, dpi=160)
    print(path)


if __name__ == "__main__":
    main()
