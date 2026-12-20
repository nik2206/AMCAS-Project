#!/usr/bin/env python3
"""B4d: 16 HBM3 channels, held-out seeds 12-14 (final numbers).

  python plot_b4d.py   -> results/partB_proposal/b4d_16_channels/{summary.csv, b4d_per_trace.csv, b4d_worlds.csv, b4d_worlds.png}

Oracle baseline: per trace, the best of RoBaRaCoCh / MOP4CLXOR with Ramulator's
default 32 B channel interleave or 256 B interleave (.I256) x 5 fixed policies.
Best single baseline: MOP4CLXOR + CAP4 with the default interleave (as before).
Worlds as in B4b: lock step (25), lock step MS (16), drift 2% (16).
Peak: 16 x 51.2 = 819.2 GB/s.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import INK, INK2, SURFACE, load, res_dir, style, summarize
from plot_b4b import CLASSES, DRIFT, FIXED, base_of, cls_of, gm

RES = res_dir("b4d")
BASE_MAPPERS = ["RoBaRaCoCh", "MOP4CLXOR", "RoBaRaCoCh.I256", "MOP4CLXOR.I256"]
CONFIGS = {
    "best single baseline": ("MOP4CLXOR", "ClosedCAP4"),
    "best single baseline, 256 B interleave": ("MOP4CLXOR.I256", "ClosedCAP4"),
    "prior art per-channel": ("MOP4CLXORX", "ClosedCAP4"),
    "prior art v1": ("MOP4CLXORXM", "ClosedCAP4"),
    "prior art v3": ("MOP4CLXORXHM", "ClosedCAP4"),
    "proposal per-channel": ("KVX128", "Adaptive"),
    "proposal v1": ("KVX128M", "Adaptive"),
    "proposal v3": ("KVX128HM", "Adaptive"),
    "proposal v1 + Adaptive2_16": ("KVX128M", "Adaptive2_16"),
    "proposal v1 mapping only (CAP4)": ("KVX128M", "ClosedCAP4"),
    "region-aware v1": ("RA128M", "Adaptive"),
    "region-aware v3": ("RA128HM", "Adaptive"),
    "region-aware v1 + CAP4": ("RA128M", "ClosedCAP4"),
    "region-aware v3 + CAP4": ("RA128HM", "ClosedCAP4"),
}
# Addendum (configs/b4d_rp.yaml): region-aware policy on the per-channel proposal.
RP_CONFIGS = {
    "proposal per-channel v1 + RAdaptive": ("KVX128", "RAdaptive"),
    "proposal per-channel v3 + RAdaptive": ("KVX128H", "RAdaptive"),
}
# Addendum (configs/b4d_v3.yaml, b4d_rp.yaml): per-channel v3 and region-aware.
PC_CONFIGS = {
    "prior art per-channel v3": ("MOP4CLXORXH", "ClosedCAP4"),
    "proposal per-channel v3": ("KVX128H", "Adaptive"),
    "proposal per-channel v3 (CAP4)": ("KVX128H", "ClosedCAP4"),
    "region-aware per-channel v1": ("RA128", "Adaptive"),
    "region-aware per-channel v3": ("RA128H", "Adaptive"),
    "region-aware per-channel v3 + CAP4": ("RA128H", "ClosedCAP4"),
    "region-aware per-channel v1 + RAdaptive": ("RA128", "RAdaptive"),
    "region-aware per-channel v3 + RAdaptive": ("RA128H", "RAdaptive"),
}
COLORS = {"best single baseline": "#d3d1c9", "prior art v1": "#8c8a83", "prior art v3": "#5f5e58",
          "proposal v1": "#f4b49a", "proposal v3": "#eb6834", "region-aware v1": "#9ec5f4",
          "region-aware v3": "#2a78d6", "proposal per-channel": "#b8461b"}


def main():
    df = load("b4d")
    # RAdaptive was only run on traces with weight regions; elsewhere it is exactly
    # Adaptive (no weight rows), so those cells come from the same mapper's Adaptive.
    rp = df[df.policy == "RAdaptive"]
    if len(rp):
        has = set(rp.trace_name)
        fill = df[(df.policy == "Adaptive") & df.mapper.isin(set(rp.mapper)) & ~df.trace_name.isin(has)].copy()
        fill["policy"] = "RAdaptive"
        df = pd.concat([df, fill], ignore_index=True)
        CONFIGS.update(RP_CONFIGS)
        COLORS["region-aware v3 + RAdaptive"] = "#1baf7a"
    else:
        print("note: 16-channel RAdaptive addendum not run yet; reporting without it")
    # Per-channel region-aware mappers ran on weight traces only; elsewhere RA128<s>
    # maps exactly as KVX128<s> (all policies equal Adaptive / CAP4 there).
    ra = df[df.mapper.isin(["RA128", "RA128H"])]
    if len(ra) and set(ra.policy) >= {"Adaptive", "ClosedCAP4", "RAdaptive"} and \
            {("KVX128H", "Adaptive")} <= set(zip(df.mapper, df.policy)):
        has = set(ra.trace_name)
        fills = []
        for s in ("", "H"):
            for pol, src in (("Adaptive", "Adaptive"), ("ClosedCAP4", "ClosedCAP4"), ("RAdaptive", "Adaptive")):
                f = df[(df.mapper == f"KVX128{s}") & (df.policy == src) & ~df.trace_name.isin(has)].copy()
                f["mapper"], f["policy"] = f"RA128{s}", pol
                fills.append(f)
        df = pd.concat([df] + fills, ignore_index=True)
        CONFIGS.update(PC_CONFIGS)
        COLORS["proposal per-channel v3"] = "#7a2e12"
    else:
        print("note: per-channel v3 / region-aware addendum not run yet; reporting without it")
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
             "oracle_cfg": "/".join(oracle_col[t]), "oracle": oracle[t]}
        for name, c in CONFIGS.items():
            r[name] = bw.loc[t, c]
        rows.append(r)
    pt = pd.DataFrame(rows)
    pt.to_csv(os.path.join(RES, "b4d_per_trace.csv"), index=False, float_format="%.3f")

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
            for ref in ("prior art v1", "prior art v3", "proposal v1"):
                r[f"vs {ref}"] = gm(series[ts] / bw.loc[ts, CONFIGS[ref]])
            ratio = series[ts] / oracle[ts]
            r["worst trace"], r["worst trace ratio"] = ratio.idxmin(), float(ratio.min())
            if c is not None:
                sr = seed_ratio.loc[ts, c]
                r["worst seed ratio"] = float(sr.min())
                r["worst seed"] = "{} s{}".format(*sr.idxmin())
            r["traces below oracle"] = int((ratio < 0.99).sum())
            wrows.append(r)
    wt = pd.DataFrame(wrows)
    wt.to_csv(os.path.join(RES, "b4d_worlds.csv"), index=False, float_format="%.3f")

    pd.set_option("display.width", 290)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 38)
    show = ["world", "config", "geomean GBps"] + [cl for _, cl in CLASSES] + \
           ["all", "vs best single", "vs prior art v1", "vs proposal v1", "worst seed ratio", "traces below oracle"]
    print(wt[show].round(3).to_string(index=False))
    print()
    print(pt[["trace", "oracle_cfg", "oracle"] + [n for n in CONFIGS if "+" not in n]].round(1).to_string(index=False))
    fig_worlds(wt)


def fig_worlds(wt):
    names = list(COLORS)
    cls = [cl for _, cl in CLASSES] + ["all"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), facecolor=SURFACE, sharey=True)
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
        ax.set_title(f"{world} ({int(d['n traces'].iloc[0])} traces)", color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("Geomean bandwidth vs oracle baseline", color=INK2, fontsize=9)
    axes[0].legend(loc="upper left", frameon=False, fontsize=7.5, ncol=2)
    fig.suptitle("B4d (HBM3 x 16 channels, held-out seeds 12-14): final comparison in both timing worlds",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, "b4d_worlds.png")
    fig.savefig(path, dpi=160)
    print(path)


if __name__ == "__main__":
    main()
