#!/usr/bin/env python3
"""B4f: final confirmation on 16 HBM3 channels, fresh seeds 18-20.

  python plot_b4f.py   -> results/partB_proposal/b4f_16ch_final_confirmation/{summary.csv, b4f_per_trace.csv, b4f_worlds.csv, b4f_worlds.png}

B4d (seeds 12-14) chose the per-channel designs (default 32 B channel interleave)
after the fact; B4f re-tests them on seeds not used for any choice.
Oracle: per trace, best of RoBaRaCoCh / MOP4CLXOR with 32 B or 256 B (.I256)
channel interleave x 5 fixed policies. Worlds as in B4b-B4e.
RA128<s> + RAdaptive and KVX128<s> + RAdaptive were only run on traces with weight
regions; elsewhere RA128<s> maps exactly as KVX128<s> and RAdaptive == Adaptive (no
weight rows), so those cells come from KVX128<s> + Adaptive.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import INK, INK2, SURFACE, load, res_dir, style, summarize
from plot_b4b import CLASSES, DRIFT, FIXED, base_of, cls_of, gm

RES = res_dir("b4f")
BASE_MAPPERS = ["RoBaRaCoCh", "MOP4CLXOR", "RoBaRaCoCh.I256", "MOP4CLXOR.I256"]
CONFIGS = {
    "best single baseline": ("MOP4CLXOR", "ClosedCAP4"),
    "prior art v1": ("MOP4CLXORX", "ClosedCAP4"),
    "prior art v3": ("MOP4CLXORXH", "ClosedCAP4"),
    "proposal v1": ("KVX128", "Adaptive"),
    "proposal v3": ("KVX128H", "Adaptive"),
    "proposal v1 + RAdaptive": ("KVX128", "RAdaptive"),
    "proposal v3 + RAdaptive": ("KVX128H", "RAdaptive"),
    "region-aware v1": ("RA128", "RAdaptive"),
    "region-aware v3": ("RA128H", "RAdaptive"),
}
COLORS = {"best single baseline": "#d3d1c9", "prior art v1": "#8c8a83", "prior art v3": "#5f5e58",
          "proposal v1": "#f4b49a", "proposal v3": "#eb6834", "region-aware v1": "#9ec5f4",
          "region-aware v3": "#2a78d6"}


def main():
    df = load("b4f")
    has = set(df.loc[df.policy == "RAdaptive", "trace_name"])
    fills = []
    for s in ("", "H"):
        src = df[(df.mapper == f"KVX128{s}") & (df.policy == "Adaptive") & ~df.trace_name.isin(has)]
        for m in (f"KVX128{s}", f"RA128{s}"):
            f = src.copy()
            f["mapper"], f["policy"] = m, "RAdaptive"
            fills.append(f)
    df = pd.concat([df] + fills, ignore_index=True)
    summarize(df, ["trace_name", "mapper", "policy"]).to_csv(os.path.join(RES, "summary.csv"), index=False,
                                                            float_format="%.4f")
    seed_bw = df.pivot_table(index=["trace_name", "seed"], columns=["mapper", "policy"], values="bw_MBps") / 1e3
    bw = seed_bw.groupby(level=0).mean()
    base_cols = [(m, p) for m in BASE_MAPPERS for p in FIXED]
    need = list(CONFIGS.values()) + base_cols
    missing = [c for c in need if c not in bw.columns]
    if missing or bw[[c for c in need if c in bw.columns]].isna().any().any():
        raise SystemExit(f"results incomplete (sweep not finished?); missing {missing}")
    oracle = bw[base_cols].max(axis=1)
    oracle_col = bw[base_cols].idxmax(axis=1)
    seed_oracle = pd.Series([seed_bw.loc[(t, s), oracle_col[t]] for t, s in seed_bw.index], index=seed_bw.index)
    seed_ratio = seed_bw.div(seed_oracle, axis=0)

    traces = sorted(bw.index, key=lambda t: (t.endswith(DRIFT), t.split("_", 1)[0], t))
    rows = []
    for t in traces:
        r = {"trace": t, "world": "drift 2%" if t.endswith(DRIFT) else "lock step", "class": cls_of(t),
             "weight regions": t in has, "oracle_cfg": "/".join(oracle_col[t]), "oracle": oracle[t]}
        for name, c in CONFIGS.items():
            r[name] = bw.loc[t, c]
        rows.append(r)
    pt = pd.DataFrame(rows)
    pt.to_csv(os.path.join(RES, "b4f_per_trace.csv"), index=False, float_format="%.3f")

    multi = [t for t in traces if t.endswith(DRIFT)]
    worlds = {"lock step": [t for t in traces if not t.endswith(DRIFT)],
              "lock step MS": [base_of(t) for t in multi], "drift 2%": multi}
    wrows = []
    for w, ts in worlds.items():
        for name, c in [("oracle baseline", None)] + list(CONFIGS.items()):
            series = oracle if c is None else bw[c]
            r = {"world": w, "config": name, "n traces": len(ts), "geomean GBps": gm(series[ts])}
            for _, cl in CLASSES + [("all", "all")]:
                idx = [t for t in ts if cl == "all" or cls_of(t) == cl]
                r[cl] = gm(series[idx] / oracle[idx]) if idx else np.nan
            r["vs best single"] = gm(series[ts] / bw.loc[ts, CONFIGS["best single baseline"]])
            for v in (1, 3):
                r[f"vs prior art v{v}"] = gm(series[ts] / bw.loc[ts, CONFIGS[f"prior art v{v}"]])
            r["vs proposal v1"] = gm(series[ts] / bw.loc[ts, CONFIGS["proposal v1"]])
            ratio = series[ts] / oracle[ts]
            r["worst trace"], r["worst trace ratio"] = ratio.idxmin(), float(ratio.min())
            if c is not None:
                sr = seed_ratio.loc[ts, c]
                r["worst seed ratio"] = float(sr.min())
                r["worst seed"] = "{} s{}".format(*sr.idxmin())
            r["traces below oracle"] = int((ratio < 0.99).sum())
            wrows.append(r)
    wt = pd.DataFrame(wrows)
    wt.to_csv(os.path.join(RES, "b4f_worlds.csv"), index=False, float_format="%.3f")

    pd.set_option("display.width", 290)
    pd.set_option("display.max_columns", 40)
    show = ["world", "config", "geomean GBps"] + [cl for _, cl in CLASSES] + \
           ["all", "vs best single", "vs prior art v1", "vs prior art v3", "vs proposal v1", "worst seed ratio",
            "traces below oracle"]
    print(wt[show].round(3).to_string(index=False))
    print()
    print(pt[pt["weight regions"]][["trace", "oracle"] + list(CONFIGS)].round(1).to_string(index=False))
    fig(wt)


def fig(wt):
    names = list(COLORS)
    cls = [cl for _, cl in CLASSES] + ["all"]
    f, axes = plt.subplots(1, 2, figsize=(14, 4.6), facecolor=SURFACE, sharey=True)
    for ax, world in zip(axes, ["lock step", "drift 2%"]):
        style(ax)
        d = wt[wt.world == world].set_index("config")
        keep = [c for c in cls if np.isfinite(d.loc["best single baseline", c])]
        w = 0.8 / len(names)
        for j, n in enumerate(names):
            xs = np.arange(len(keep)) + (j - (len(names) - 1) / 2) * w
            ax.bar(xs, [d.loc[n, c] for c in keep], w, color=COLORS[n], edgecolor=SURFACE, linewidth=1, label=n)
        ax.axhline(1.0, color=INK2, linewidth=0.8, linestyle="--")
        ax.set_xticks(range(len(keep)), keep)
        ax.set_yscale("log")
        ax.set_yticks([0.5, 0.75, 1, 1.5, 2, 3, 4, 6], ["0.5", "0.75", "1", "1.5", "2", "3", "4", "6"])
        ax.minorticks_off()
        ax.set_title(f"{world} ({int(d['n traces'].iloc[0])} traces)", color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("Geomean bandwidth vs oracle baseline (log)", color=INK2, fontsize=9)
    axes[0].legend(loc="upper left", frameon=False, fontsize=7.5, ncol=2)
    f.suptitle("B4f (HBM3 x 16 channels, fresh seeds 18-20): final confirmation, both timing worlds",
               x=0.01, ha="left", color=INK, fontsize=11)
    f.tight_layout()
    path = os.path.join(RES, "b4f_worlds.png")
    f.savefig(path, dpi=160)
    print(path)


if __name__ == "__main__":
    main()
