#!/usr/bin/env python3
"""B4e: region-aware policy (RAdaptive) with and without region-aware mapping, seeds 15-17.

  python plot_b4e.py   -> results/partB_proposal/b4e_region_aware_policy/{summary.csv, b4e_per_trace.csv, b4e_worlds.csv, b4e_worlds.png}

RAdaptive = AdaptiveCAP whose rows in declared weight regions close after 4
accesses and do not train (B4e). Configurations: prior art; proposal KVX128<s> +
Adaptive; "policy only" KVX128<s> + RAdaptive; "region-aware" RA128<s> + RAdaptive
(mapping and policy); RA128<s> + Adaptive (mapping only, as in B4c).

Same definitions as plot_b4b.py / plot_b4b2.py (oracle, best single, worlds).
RA128<s> sends weight regions (attention weights, experts) to MOP4CLXORX<s> and the
rest to KVX128<s>. It was only simulated on traces that have weight regions (a4,
a5); on the others it maps every address exactly as KVX128<s> does, so its cells
are taken from KVX128<s> with the same policy (column "RA simulated" says which).
Hash versions: v1 (suffix "") and v3 (suffix "H").
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import INK, INK2, SURFACE, load, res_dir, style, summarize
from plot_b4b import BASE_MAPPERS, CLASSES, DRIFT, FIXED, base_of, cls_of, gm

RES = res_dir("b4e")
VERS = {1: "", 3: "H"}
CONFIGS = {"best single baseline": ("MOP4CLXOR", "ClosedCAP4")}
for v, s_ in VERS.items():
    CONFIGS[f"prior art v{v}"] = (f"MOP4CLXORX{s_}", "ClosedCAP4")
for v, s_ in VERS.items():
    CONFIGS[f"proposal v{v}"] = (f"KVX128{s_}", "Adaptive")
    CONFIGS[f"policy only v{v}"] = (f"KVX128{s_}", "RAdaptive")
    CONFIGS[f"region-aware v{v}"] = (f"RA128{s_}", "RAdaptive")
    CONFIGS[f"mapping only v{v}"] = (f"RA128{s_}", "Adaptive")
COLORS = {"best single baseline": "#d3d1c9", "prior art v1": "#8c8a83", "proposal v1": "#f4b49a",
          "region-aware v1": "#eb6834", "prior art v3": "#5f5e58", "proposal v3": "#9ec5f4",
          "region-aware v3": "#2a78d6"}


def main():
    df = load("b4e")
    # RA on traces without weight regions == the proposal (identical addresses, and
    # RAdaptive == Adaptive without weight rows): copy those runs, same policy.
    has_ra = set(df.loc[df.mapper.str.startswith("RA128"), "trace_name"])
    fill = []
    for s_ in VERS.values():
        d = df[(df.mapper == f"KVX128{s_}") & ~df.trace_name.isin(has_ra)].copy()
        d["mapper"] = f"RA128{s_}"
        fill.append(d)
    df = pd.concat([df] + fill, ignore_index=True)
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
             "RA simulated": t in has_ra, "oracle_cfg": "/".join(oracle_col[t]), "oracle": oracle[t]}
        for name, c in CONFIGS.items():
            r[name] = bw.loc[t, c]
        rows.append(r)
    pt = pd.DataFrame(rows)
    pt.to_csv(os.path.join(RES, "b4e_per_trace.csv"), index=False, float_format="%.3f")

    multi = [t for t in traces if t.endswith(DRIFT)]
    worlds = {"lock step": [t for t in traces if not t.endswith(DRIFT)],
              "lock step MS": [base_of(t) for t in multi], "drift 2%": multi}
    wrows = []
    for w, ts in worlds.items():
        for name, c in CONFIGS.items():
            series = bw[c]
            r = {"world": w, "config": name, "n traces": len(ts)}
            for _, cl in CLASSES + [("all", "all")]:
                idx = [t for t in ts if cl == "all" or cls_of(t) == cl]
                r[cl] = gm(series[idx] / oracle[idx]) if idx else np.nan
            r["vs best single"] = gm(series[ts] / bw.loc[ts, CONFIGS["best single baseline"]])
            for v in VERS:
                r[f"vs prior art v{v}"] = gm(series[ts] / bw.loc[ts, CONFIGS[f"prior art v{v}"]])
                r[f"vs proposal v{v}"] = gm(series[ts] / bw.loc[ts, CONFIGS[f"proposal v{v}"]])
            ratio = series[ts] / oracle[ts]
            r["worst trace"], r["worst trace ratio"] = ratio.idxmin(), float(ratio.min())
            sr = seed_ratio.loc[ts, c]
            r["worst seed ratio"] = float(sr.min())
            r["worst seed"] = "{} s{}".format(*sr.idxmin())
            r["traces below oracle"] = int((ratio < 0.99).sum())
            wrows.append(r)
    wt = pd.DataFrame(wrows)
    wt.to_csv(os.path.join(RES, "b4e_worlds.csv"), index=False, float_format="%.3f")

    pd.set_option("display.width", 280)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 36)
    show = ["world", "config"] + [cl for _, cl in CLASSES] + ["all", "vs best single", "vs prior art v1",
                                                              "vs proposal v1", "worst seed ratio", "traces below oracle"]
    print(wt[show].round(3).to_string(index=False))
    print()
    cols = ["trace", "RA simulated", "oracle"] + [n for n in CONFIGS if n != "best single baseline"]
    print(pt[pt["RA simulated"]][cols].round(3).to_string(index=False))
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
    fig.suptitle("B4e (HBM3, held-out seeds 15-17): region-aware mapping + region-aware policy",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, "b4e_worlds.png")
    fig.savefig(path, dpi=160)
    print(path)


if __name__ == "__main__":
    main()
