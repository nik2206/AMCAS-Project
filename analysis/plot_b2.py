#!/usr/bin/env python3
"""B2 head-to-head and B3 ablation from results/partB_proposal/b2_head_to_head_and_ablation/results.csv.

  python plot_b2.py   -> results/partB_proposal/b2_head_to_head_and_ablation/{b2_speedup.png, b3_ablation.png, summary.csv,
                                     b2_per_trace.csv, b2_classes.csv, b3_ablation.csv}

References (computed from the data, not assumed):
  best single baseline  the Ramulator mapper x fixed policy with the highest
                        geomean bandwidth over all traces (one config for all)
  oracle baseline       per trace, the best Ramulator mapper x fixed policy
Configurations compared:
  proposal              KVX128 + Adaptive (cap ladder 4/8/16)
  prior-art control     MOP4CLXORX (baseline + the same row hash) + Adaptive / best fixed
Speedups are ratios of seed-mean bandwidth; *_seed_std is the std over seeds of
the per-seed ratio. Geomeans are over traces (per class and overall).
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import INK, INK2, SURFACE, load, res_dir, style

RES = res_dir("b2")
BASE_MAPPERS = ["RoBaRaCoCh", "MOP4CLXOR"]
FIXED = ["Open", "Closed", "ClosedCAP4", "ClosedCAP8", "ClosedCAP16"]
CLASSES = [("a0", "classic"), ("a1", "chunked"), ("a2", "KV single seq"), ("a3", "KV batched"),
           ("a4", "MoE"), ("a5", "decode step")]
GREY, GREY2 = "#b4b2a9", "#5f5e58"
ORANGE, BLUE, GREEN = "#eb6834", "#2a78d6", "#1baf7a"


def gm(x):
    x = np.asarray(x, dtype=float)
    return float(np.exp(np.log(x).mean()))


def cls_of(trace):
    return dict(CLASSES)[trace.split("_", 1)[0]]


def main():
    df = load("b2")
    seed_bw = df.pivot_table(index=["trace_name", "seed"], columns=["mapper", "policy"], values="bw_MBps")
    bw = seed_bw.groupby(level=0).mean()
    hit = df.pivot_table(index="trace_name", columns=["mapper", "policy"], values="hit_rate")
    lat = df.pivot_table(index="trace_name", columns=["mapper", "policy"], values="avg_read_lat_cyc")
    order = sorted(bw.index, key=lambda t: (t.split("_", 1)[0], t))
    bw, hit, lat = bw.loc[order], hit.loc[order], lat.loc[order]

    base_cols = [(m, p) for m in BASE_MAPPERS for p in FIXED]
    best_single = max(base_cols, key=lambda c: gm(bw[c]))
    oracle_col = bw[base_cols].idxmax(axis=1)
    oracle = bw[base_cols].max(axis=1)
    seed_oracle = pd.Series([seed_bw.loc[(t, s), oracle_col[t]] for t, s in seed_bw.index], index=seed_bw.index)

    def best_fixed(mapper):
        return max([(mapper, p) for p in FIXED], key=lambda c: gm(bw[c]))

    configs = {
        "oracle baseline": None,
        f"best single baseline ({best_single[0]}+{best_single[1]})": best_single,
        "MOP4CLXOR + Adaptive (policy only)": ("MOP4CLXOR", "Adaptive"),
        f"MOP4CLXORX + {best_fixed('MOP4CLXORX')[1]} (hash only, prior art)": best_fixed("MOP4CLXORX"),
        "MOP4CLXORX + Adaptive (prior art + policy)": ("MOP4CLXORX", "Adaptive"),
        f"KVX128 + {best_fixed('KVX128')[1]} (mapping only)": best_fixed("KVX128"),
        "KVX128 + Adaptive (proposal)": ("KVX128", "Adaptive"),
        "KVX128 + Adaptive2_16": ("KVX128", "Adaptive2_16"),
        "KVX256 + Adaptive": ("KVX256", "Adaptive"),
    }

    # Per-trace table
    rows = []
    for t in order:
        r = {"trace": t, "class": cls_of(t), "oracle_cfg": "/".join(oracle_col[t]), "oracle_GBps": oracle[t] / 1e3,
             "best_single_GBps": bw.loc[t, best_single] / 1e3}
        for name, c in configs.items():
            if c is None:
                continue
            key = name.split(" (")[0]
            r[f"{key} GBps"] = bw.loc[t, c] / 1e3
            r[f"{key} vs oracle"] = bw.loc[t, c] / oracle[t]
            per_seed = seed_bw.loc[t, c] / seed_oracle.loc[t]
            r[f"{key} vs oracle seed_std"] = float(per_seed.std())
        prop = ("KVX128", "Adaptive")
        r.update({"proposal hit": hit.loc[t, prop], "best_single hit": hit.loc[t, best_single],
                  "proposal lat_cyc": lat.loc[t, prop], "best_single lat_cyc": lat.loc[t, best_single]})
        rows.append(r)
    per_trace = pd.DataFrame(rows)
    per_trace.to_csv(os.path.join(RES, "b2_per_trace.csv"), index=False, float_format="%.4f")

    # Per-class geomeans (vs oracle and vs best single), B2 + B3 in one table
    crow = []
    for name, c in configs.items():
        series = oracle if c is None else bw[c]
        r = {"config": name}
        for _, cl in CLASSES + [("all", "all")]:
            idx = [t for t in order if cl == "all" or cls_of(t) == cl]
            r[f"{cl} vs oracle"] = gm(series[idx] / oracle[idx])
            r[f"{cl} vs best single"] = gm(series[idx] / bw.loc[idx, best_single])
        r["worst vs oracle"] = float((series / oracle).min())
        r["worst trace"] = (series / oracle).idxmin()
        crow.append(r)
    classes = pd.DataFrame(crow)
    classes.to_csv(os.path.join(RES, "b2_classes.csv"), index=False, float_format="%.3f")

    df.to_csv(os.path.join(RES, "summary.csv"), index=False)
    print(f"best single baseline: {best_single}")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    show = ["config"] + [f"{cl} vs oracle" for _, cl in CLASSES + [("all", "all")]] + ["all vs best single", "worst vs oracle", "worst trace"]
    print(classes[show].round(3).to_string(index=False))
    print()
    cols = ["trace", "oracle_cfg", "oracle_GBps", "best_single_GBps", "MOP4CLXORX + Adaptive GBps", "KVX128 + Adaptive GBps",
            "KVX128 + Adaptive vs oracle", "KVX128 + Adaptive vs oracle seed_std", "proposal hit", "best_single hit"]
    print(per_trace[cols].round(3).to_string(index=False))

    fig_speedup(per_trace)
    fig_ablation(classes)


def fig_speedup(pt):
    fig, ax = plt.subplots(figsize=(11, 8.6), facecolor=SURFACE)
    style(ax, grid="x")
    y = np.arange(len(pt))[::-1]
    h = 0.27
    series = [("best_single_GBps", None, GREY, "best single baseline"),
              ("MOP4CLXORX + Adaptive GBps", None, GREY2, "MOP4CLXOR + row hash + Adaptive (prior art + B)"),
              ("KVX128 + Adaptive GBps", None, ORANGE, "KVX128 + Adaptive (proposal)")]
    for k, (col, _, color, label) in enumerate(series):
        ax.barh(y + (1 - k) * h, pt[col] / pt["oracle_GBps"], h, color=color, edgecolor=SURFACE, linewidth=1, label=label)
    ax.axvline(1.0, color=INK2, linewidth=1, linestyle="--")
    ax.set_yticks(y, [t.split("_", 1)[1] + f"  [{cls_of(t)}]" for t in pt.trace], fontsize=7.5)
    ax.set_xlabel("Bandwidth relative to the per-trace oracle baseline (dashed = 1.0)", color=INK2, fontsize=9)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.suptitle("B2 (HBM3, Ramulator, seeds 0-2): speedup over the best baseline mapper+policy for each trace",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.subplots_adjust(left=0.27, right=0.98, top=0.95, bottom=0.06)
    path = os.path.join(RES, "b2_speedup.png")
    fig.savefig(path, dpi=160)
    print(path)


def fig_ablation(classes):
    keep = [c for c in classes.config if c.startswith(("best single", "MOP4CLXOR + Adaptive", "MOP4CLXORX +", "KVX128 + "))
            and "Adaptive2_16" not in c]
    colors = {0: GREY, 1: "#d3d1c9", 2: "#8c8a83", 3: GREY2, 4: BLUE, 5: ORANGE}
    names = [cl for _, cl in CLASSES] + ["all"]
    d = classes.set_index("config").loc[keep]
    fig, ax = plt.subplots(figsize=(12, 4.4), facecolor=SURFACE)
    style(ax)
    w = 0.8 / len(keep)
    for j, cfg in enumerate(keep):
        xs = np.arange(len(names)) + (j - (len(keep) - 1) / 2) * w
        ax.bar(xs, [d.loc[cfg, f"{n} vs best single"] for n in names], w, color=colors.get(j, BLUE),
               edgecolor=SURFACE, linewidth=1, label=cfg)
    ax.axhline(1.0, color=INK2, linewidth=0.8, linestyle="--")
    ax.set_xticks(range(len(names)), names)
    ax.set_ylabel("Geomean speedup over best single baseline", color=INK2, fontsize=9)
    ax.legend(loc="upper left", frameon=False, fontsize=7.5, ncol=2)
    fig.suptitle("B3 ablation (HBM3, seeds 0-2): what each piece buys, per traffic class", x=0.01, ha="left",
                 color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, "b3_ablation.png")
    fig.savefig(path, dpi=160)
    print(path)


if __name__ == "__main__":
    main()
