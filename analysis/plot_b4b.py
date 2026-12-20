#!/usr/bin/env python3
"""B4b: row-hash fix (v2) and the no-hash layout, in both timing worlds.

  python plot_b4b.py   -> results/partB_proposal/b4b_row_hash_v2/{summary.csv, b4b_per_trace.csv, b4b_worlds.csv,
                                       b4b_worlds.png, b4b_fix.png}

Worlds (configs/b4b.yaml, seeds 3-5):
  lock step     the 25 B2 traces, strict round-robin (as in B2)
  lock step MS  the 16 multi-stream traces of those (a3, a4, a5), for a like-for-like
                comparison with the drift world
  drift 2%      the same 16 multi-stream traces with --drift 0.02 (_dr02)
References, per trace (as in B2 / B4a):
  oracle baseline       best Ramulator mapper (RoBaRaCoCh, MOP4CLXOR) x fixed policy
  best single baseline  MOP4CLXOR + ClosedCAP4 (the B2 choice, kept fixed)
Bandwidths are seed means; geomeans are over traces. "worst seed" is the lowest
per-seed ratio to the oracle over all traces of a world, which is where the v1
row-hash flaw showed up in B2 (one seed of MoE E8 T1).
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import INK, INK2, SURFACE, load, res_dir, style, summarize

RES = res_dir("b4b")
BASE_MAPPERS = ["RoBaRaCoCh", "MOP4CLXOR"]
FIXED = ["Open", "Closed", "ClosedCAP4", "ClosedCAP8", "ClosedCAP16"]
DRIFT = "_dr02"
CLASSES = [("a0", "classic"), ("a1", "chunked"), ("a2", "KV single"), ("a3", "KV batched"),
           ("a4", "MoE"), ("a5", "decode step")]
CONFIGS = {  # name -> (mapper, policy)
    "best single baseline": ("MOP4CLXOR", "ClosedCAP4"),
    "prior art v1 (MOP4CLXORX+CAP4)": ("MOP4CLXORX", "ClosedCAP4"),
    "prior art v2 (MOP4CLXORXF+CAP4)": ("MOP4CLXORXF", "ClosedCAP4"),
    "prior art v2 + Adaptive": ("MOP4CLXORXF", "Adaptive"),
    "proposal v1 (KVX128+Adaptive)": ("KVX128", "Adaptive"),
    "proposal v2 (KVX128F+Adaptive)": ("KVX128F", "Adaptive"),
    "KVX128F+Adaptive2_16": ("KVX128F", "Adaptive2_16"),
    "KVX128F+CAP4 (mapping only)": ("KVX128F", "ClosedCAP4"),
    "no hash (KVC128+Adaptive)": ("KVC128", "Adaptive"),
    "KVC128+Adaptive2_16": ("KVC128", "Adaptive2_16"),
}
GREY, GREY2, ORANGE, BLUE, GREEN = "#b4b2a9", "#5f5e58", "#eb6834", "#2a78d6", "#1baf7a"


def gm(x):
    return float(np.exp(np.log(np.asarray(x, dtype=float)).mean()))


def base_of(t):
    return t[: -len(DRIFT)] if t.endswith(DRIFT) else t


def cls_of(t):
    return dict(CLASSES)[t.split("_", 1)[0]]


def main():
    df = load("b4b")
    summarize(df, ["trace_name", "mapper", "policy"]).to_csv(os.path.join(RES, "summary.csv"), index=False,
                                                            float_format="%.4f")
    seed_bw = df.pivot_table(index=["trace_name", "seed"], columns=["mapper", "policy"], values="bw_MBps") / 1e3
    bw = seed_bw.groupby(level=0).mean()
    hit = df.pivot_table(index="trace_name", columns=["mapper", "policy"], values="hit_rate")
    base_cols = [(m, p) for m in BASE_MAPPERS for p in FIXED]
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
        for name in ("prior art v1 (MOP4CLXORX+CAP4)", "prior art v2 (MOP4CLXORXF+CAP4)",
                     "proposal v1 (KVX128+Adaptive)", "proposal v2 (KVX128F+Adaptive)"):
            s = seed_ratio.loc[t, CONFIGS[name]]
            r[f"{name.split(' (')[0]} seed min/max"] = float(s.min() / s.max())
        r["proposal v2 hit"] = hit.loc[t, CONFIGS["proposal v2 (KVX128F+Adaptive)"]]
        r["best single hit"] = hit.loc[t, CONFIGS["best single baseline"]]
        rows.append(r)
    pt = pd.DataFrame(rows)
    pt.to_csv(os.path.join(RES, "b4b_per_trace.csv"), index=False, float_format="%.3f")

    multi = [t for t in traces if t.endswith(DRIFT)]
    worlds = {"lock step": [t for t in traces if not t.endswith(DRIFT)],
              "lock step MS": [base_of(t) for t in multi],
              "drift 2%": multi}
    wrows = []
    for w, ts in worlds.items():
        for name, c in [("oracle baseline", None)] + list(CONFIGS.items()):
            series = oracle if c is None else bw[c]
            r = {"world": w, "config": name, "n traces": len(ts), "oracle GBps": gm(oracle[ts])}
            for _, cl in CLASSES + [("all", "all")]:
                idx = [t for t in ts if cl == "all" or cls_of(t) == cl]
                r[cl] = gm(series[idx] / oracle[idx]) if idx else np.nan
            r["vs best single"] = gm(series[ts] / bw.loc[ts, CONFIGS["best single baseline"]])
            ratio = series[ts] / oracle[ts]
            r["worst trace"], r["worst trace ratio"] = ratio.idxmin(), float(ratio.min())
            if c is not None:
                sr = seed_ratio.loc[ts, c]
                r["worst seed ratio"] = float(sr.min())
                r["worst seed"] = "{} s{}".format(*sr.idxmin())
            wrows.append(r)
    wt = pd.DataFrame(wrows)
    wt.to_csv(os.path.join(RES, "b4b_worlds.csv"), index=False, float_format="%.3f")

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 40)
    show = ["world", "config"] + [cl for _, cl in CLASSES] + ["all", "vs best single", "worst trace ratio",
                                                              "worst seed ratio", "worst seed"]
    print(wt[show].round(3).to_string(index=False))
    print()
    cols = ["trace", "oracle_cfg", "oracle"] + [n for n in CONFIGS if not n.startswith(("KVX128F+", "KVC128+"))] + \
           [c for c in pt.columns if c.endswith("seed min/max")]
    print(pt[cols].round(3).to_string(index=False))

    fig_worlds(wt)
    fig_fix(pt)


def fig_worlds(wt):
    names = ["best single baseline", "prior art v1 (MOP4CLXORX+CAP4)", "prior art v2 (MOP4CLXORXF+CAP4)",
             "proposal v1 (KVX128+Adaptive)", "proposal v2 (KVX128F+Adaptive)", "no hash (KVC128+Adaptive)"]
    colors = [GREY, "#d3d1c9", GREY2, "#f4b49a", ORANGE, BLUE]
    cls = [cl for _, cl in CLASSES] + ["all"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), facecolor=SURFACE, sharey=True)
    for ax, world in zip(axes, ["lock step", "drift 2%"]):
        style(ax)
        d = wt[wt.world == world].set_index("config")
        keep = [c for c in cls if np.isfinite(d.loc[names[0], c])]
        w = 0.8 / len(names)
        for j, (n, col) in enumerate(zip(names, colors)):
            xs = np.arange(len(keep)) + (j - (len(names) - 1) / 2) * w
            ax.bar(xs, [d.loc[n, c] for c in keep], w, color=col, edgecolor=SURFACE, linewidth=1, label=n)
        ax.axhline(1.0, color=INK2, linewidth=0.8, linestyle="--")
        ax.set_xticks(range(len(keep)), keep)
        ax.set_title(f"{world} ({int(d['n traces'].iloc[0])} traces)", color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("Geomean bandwidth vs oracle baseline", color=INK2, fontsize=9)
    axes[0].legend(loc="upper left", frameon=False, fontsize=7.5, ncol=2)
    fig.suptitle("B4b (HBM3, fresh seeds 3-5): row-hash fix (v2) and no-hash layout, in both timing worlds",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, "b4b_worlds.png")
    fig.savefig(path, dpi=160)
    print(path)


def fig_fix(pt):
    """Per trace: v2 / v1 bandwidth for the proposal and the prior-art control."""
    fig, ax = plt.subplots(figsize=(11, 0.22 * len(pt) + 1.6), facecolor=SURFACE)
    style(ax, grid="x")
    y = np.arange(len(pt))[::-1]
    h = 0.4
    ax.barh(y + h / 2, pt["prior art v2 (MOP4CLXORXF+CAP4)"] / pt["prior art v1 (MOP4CLXORX+CAP4)"], h,
            color=GREY2, edgecolor=SURFACE, label="prior art: v2 / v1")
    ax.barh(y - h / 2, pt["proposal v2 (KVX128F+Adaptive)"] / pt["proposal v1 (KVX128+Adaptive)"], h,
            color=ORANGE, edgecolor=SURFACE, label="proposal: v2 / v1")
    ax.axvline(1.0, color=INK2, linewidth=1, linestyle="--")
    ax.set_yticks(y, pt.trace, fontsize=7)
    ax.set_xlabel("Bandwidth with the fixed row hash relative to the old one (seed mean)", color=INK2, fontsize=9)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.suptitle("B4b: effect of the row-hash fix per trace (seeds 3-5)", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, "b4b_fix.png")
    fig.savefig(path, dpi=160)
    print(path)


if __name__ == "__main__":
    main()
