#!/usr/bin/env python3
"""B4b2: row hashes v1-v4 on held-out seeds 6-8, in both timing worlds.

  python plot_b4b2.py   -> results/partB_proposal/b4b2_row_hash_v3_v4/{summary.csv, b4b2_per_trace.csv, b4b2_worlds.csv,
                                         b4b2_worlds.png, b4b2_versions.png}

Same definitions as plot_b4b.py (oracle = best RoBaRaCoCh/MOP4CLXOR x fixed
policy per trace; best single = MOP4CLXOR + CAP4; worlds: lock step (25
traces), lock step MS (the 16 multi-stream ones), drift 2% (those 16 at 2%)).
Hash versions: v1 = B2 (KVX128 / MOP4CLXORX), v2 = F, v3 = H, v4 = J.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import INK, INK2, SURFACE, load, res_dir, style, summarize
from plot_b4b import BASE_MAPPERS, CLASSES, DRIFT, FIXED, base_of, cls_of, gm

RES = res_dir("b4b2")
SUFFIX = {1: "", 2: "F", 3: "H", 4: "J"}
CONFIGS = {"best single baseline": ("MOP4CLXOR", "ClosedCAP4")}
for v, s in SUFFIX.items():
    CONFIGS[f"prior art v{v}"] = (f"MOP4CLXORX{s}", "ClosedCAP4")
for v, s in SUFFIX.items():
    CONFIGS[f"proposal v{v}"] = (f"KVX128{s}", "Adaptive")
for v, s in SUFFIX.items():
    CONFIGS[f"proposal v{v} + Adaptive2_16"] = (f"KVX128{s}", "Adaptive2_16")
for v, s in SUFFIX.items():
    CONFIGS[f"proposal v{v} mapping only (CAP4)"] = (f"KVX128{s}", "ClosedCAP4")
COLORS = {1: "#5f5e58", 2: "#b4b2a9", 3: "#2a78d6", 4: "#eb6834"}


def main():
    df = load("b4b2")
    summarize(df, ["trace_name", "mapper", "policy"]).to_csv(os.path.join(RES, "summary.csv"), index=False,
                                                            float_format="%.4f")
    seed_bw = df.pivot_table(index=["trace_name", "seed"], columns=["mapper", "policy"], values="bw_MBps") / 1e3
    bw = seed_bw.groupby(level=0).mean()
    base_cols = [(m, p) for m in BASE_MAPPERS for p in FIXED]
    missing = [c for c in list(CONFIGS.values()) + base_cols if c not in bw.columns]
    if missing:
        raise SystemExit(f"missing configs in results (sweep not finished?): {missing}")
    if bw[list(CONFIGS.values()) + base_cols].isna().any().any():
        raise SystemExit("some trace x config cells are empty (sweep not finished?)")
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
        for v in SUFFIX:
            s = seed_ratio.loc[t, CONFIGS[f"proposal v{v}"]]
            r[f"proposal v{v} seed min/max"] = float(s.min() / s.max())
        rows.append(r)
    pt = pd.DataFrame(rows)
    pt.to_csv(os.path.join(RES, "b4b2_per_trace.csv"), index=False, float_format="%.3f")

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
            if name.startswith("proposal v") and " " not in name[len("proposal v"):]:
                r["vs prior art same hash"] = gm(series[ts] / bw.loc[ts, CONFIGS[name.replace("proposal", "prior art")]])
            ratio = series[ts] / oracle[ts]
            r["worst trace"], r["worst trace ratio"] = ratio.idxmin(), float(ratio.min())
            sr = seed_ratio.loc[ts, c]
            r["worst seed ratio"] = float(sr.min())
            r["worst seed"] = "{} s{}".format(*sr.idxmin())
            r["traces below oracle"] = int((ratio < 0.99).sum())
            wrows.append(r)
    wt = pd.DataFrame(wrows)
    wt.to_csv(os.path.join(RES, "b4b2_worlds.csv"), index=False, float_format="%.3f")

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 44)
    show = ["world", "config"] + [cl for _, cl in CLASSES] + ["all", "vs best single", "vs prior art same hash",
                                                              "worst seed ratio", "worst seed", "traces below oracle"]
    print(wt[show].round(3).to_string(index=False))
    print()
    cols = ["trace", "oracle"] + [f"prior art v{v}" for v in SUFFIX] + [f"proposal v{v}" for v in SUFFIX] + \
           [f"proposal v{v} seed min/max" for v in SUFFIX]
    print(pt[cols].round(3).to_string(index=False))
    fig_worlds(wt)
    fig_versions(pt)


def fig_worlds(wt):
    cls = [cl for _, cl in CLASSES] + ["all"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), facecolor=SURFACE, sharey=True)
    for ax, world in zip(axes, ["lock step", "drift 2%"]):
        style(ax)
        d = wt[wt.world == world].set_index("config")
        keep = [c for c in cls if np.isfinite(d.loc["best single baseline", c])]
        names = [("best single baseline", "#d3d1c9")] + [(f"prior art v{v}", None) for v in (1, 4)] + \
                [(f"proposal v{v}", COLORS[v]) for v in SUFFIX]
        w = 0.8 / len(names)
        for j, (n, col) in enumerate(names):
            xs = np.arange(len(keep)) + (j - (len(names) - 1) / 2) * w
            ax.bar(xs, [d.loc[n, c] for c in keep], w, color=col or "#8c8a83", edgecolor=SURFACE, linewidth=1,
                   label=n, hatch="//" if n.startswith("prior") else None)
        ax.axhline(1.0, color=INK2, linewidth=0.8, linestyle="--")
        ax.set_xticks(range(len(keep)), keep)
        ax.set_title(f"{world} ({int(d['n traces'].iloc[0])} traces)", color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("Geomean bandwidth vs oracle baseline", color=INK2, fontsize=9)
    axes[0].legend(loc="upper left", frameon=False, fontsize=7.5, ncol=2)
    fig.suptitle("B4b2 (HBM3, held-out seeds 6-8): row hash v1-v4, both timing worlds", x=0.01, ha="left",
                 color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, "b4b2_worlds.png")
    fig.savefig(path, dpi=160)
    print(path)


def fig_versions(pt):
    """Per trace: proposal v2/v3/v4 relative to v1."""
    fig, ax = plt.subplots(figsize=(11, 0.24 * len(pt) + 1.6), facecolor=SURFACE)
    style(ax, grid="x")
    y = np.arange(len(pt))[::-1]
    h = 0.27
    for k, v in enumerate((2, 3, 4)):
        ax.barh(y + (1 - k) * h, pt[f"proposal v{v}"] / pt["proposal v1"], h, color=COLORS[v], edgecolor=SURFACE,
                label=f"proposal v{v} / v1")
    ax.axvline(1.0, color=INK2, linewidth=1, linestyle="--")
    ax.set_yticks(y, pt.trace, fontsize=7)
    ax.set_xlabel("Bandwidth relative to the v1 row hash (seed mean)", color=INK2, fontsize=9)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.suptitle("B4b2: each new row hash vs v1, per trace (seeds 6-8)", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, "b4b2_versions.png")
    fig.savefig(path, dpi=160)
    print(path)


if __name__ == "__main__":
    main()
