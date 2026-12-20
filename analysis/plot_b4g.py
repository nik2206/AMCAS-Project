#!/usr/bin/env python3
"""B4g: non-linear row hash v5 ("N" mappers) vs the linear hashes v1 / v3.

  python plot_b4g.py  -> results/partB_proposal/b4g_nonlinear_row_hash_v5/{b4g_per_trace.csv, b4g_worlds.csv, b4g_seed_spread.csv,
                                      b4g_b7.csv, b4g_worlds.png}

Fresh seeds 24-26, 41 traces (25 lock step + 16 multi-stream at 2% drift), HBM3
at 1 and 16 channels (per-channel mappers behind the default 32 B channel
interleave). Oracle per trace and channel count: best baseline mapper x 5 fixed
policies (with .I256 at 16 channels). Also v5 on the B7 real-input (b7c) and
real-kernel (b7b) traces, seeds 21-23, against the B7 baselines and v1 runs.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import INK, INK2, SURFACE, load, res_dir, style
from plot_b4b import CLASSES, DRIFT, FIXED, base_of, cls_of, gm

RES = res_dir("b4g")
BASE = {1: ["RoBaRaCoCh", "MOP4CLXOR"], 16: ["RoBaRaCoCh", "MOP4CLXOR", "RoBaRaCoCh.I256", "MOP4CLXOR.I256"]}
CONFIGS = {
    "best single baseline": ("MOP4CLXOR", "ClosedCAP4"),
    "prior art v1": ("MOP4CLXORX", "ClosedCAP4"),
    "prior art v3": ("MOP4CLXORXH", "ClosedCAP4"),
    "prior art v5": ("MOP4CLXORXN", "ClosedCAP4"),
    "proposal v1": ("KVX128", "Adaptive"),
    "proposal v3": ("KVX128H", "Adaptive"),
    "proposal v5": ("KVX128N", "Adaptive"),
}
COLORS = {"best single baseline": "#d3d1c9", "prior art v1": "#b4b2a9", "prior art v5": "#5f5e58",
          "proposal v1": "#f4b49a", "proposal v3": "#eb6834", "proposal v5": "#2a78d6"}


def tables(df, ch):
    df = df[df.channels == ch]
    seed_bw = df.pivot_table(index=["trace_name", "seed"], columns=["mapper", "policy"], values="bw_MBps") / 1e3
    bw = seed_bw.groupby(level=0).mean()
    base_cols = [(m, p) for m in BASE[ch] for p in FIXED]
    need = list(CONFIGS.values()) + base_cols
    missing = [c for c in need if c not in bw.columns]
    if missing or bw[need].isna().any().any():
        raise SystemExit(f"{ch} ch: results incomplete (sweep not finished?); missing {missing}")
    oracle = bw[base_cols].max(axis=1)
    ocol = bw[base_cols].idxmax(axis=1)
    seed_oracle = pd.Series([seed_bw.loc[(t, s), ocol[t]] for t, s in seed_bw.index], index=seed_bw.index)
    seed_ratio = seed_bw.div(seed_oracle, axis=0)
    return seed_bw, bw, oracle, ocol, seed_ratio


def main():
    df = load("b4g")
    prow, wrows, srows = [], [], []
    for ch in (1, 16):
        seed_bw, bw, oracle, ocol, seed_ratio = tables(df, ch)
        traces = sorted(bw.index, key=lambda t: (t.endswith(DRIFT), t.split("_", 1)[0], t))
        for t in traces:
            r = {"channels": ch, "trace": t, "world": "drift 2%" if t.endswith(DRIFT) else "lock step",
                 "class": cls_of(t), "oracle_cfg": "/".join(ocol[t]), "oracle": oracle[t]}
            r.update({n: bw.loc[t, c] for n, c in CONFIGS.items()})
            prow.append(r)
            # seed spread (min/max over the 3 seeds) per hash: the lottery measure
            s = {"channels": ch, "trace": t}
            for n, c in CONFIGS.items():
                v = seed_bw.loc[t, c]
                s[n] = float(v.min() / v.max())
            srows.append(s)
        multi = [t for t in traces if t.endswith(DRIFT)]
        worlds = {"lock step": [t for t in traces if not t.endswith(DRIFT)],
                  "lock step MS": [base_of(t) for t in multi], "drift 2%": multi}
        for w, ts in worlds.items():
            for name, c in [("oracle baseline", None)] + list(CONFIGS.items()):
                series = oracle if c is None else bw[c]
                r = {"channels": ch, "world": w, "config": name, "n traces": len(ts),
                     "geomean GBps": gm(series[ts])}
                for _, cl in CLASSES + [("all", "all")]:
                    idx = [t for t in ts if cl == "all" or cls_of(t) == cl]
                    r[cl] = gm(series[idx] / oracle[idx]) if idx else np.nan
                for v in (1, 3, 5):
                    r[f"vs prior art v{v}"] = gm(series[ts] / bw.loc[ts, CONFIGS[f"prior art v{v}"]])
                r["vs proposal v1"] = gm(series[ts] / bw.loc[ts, CONFIGS["proposal v1"]])
                ratio = series[ts] / oracle[ts]
                r["worst trace"], r["worst trace ratio"] = ratio.idxmin(), float(ratio.min())
                r["traces below oracle"] = int((ratio < 0.99).sum())
                if c is not None:
                    sr = seed_ratio.loc[ts, c]
                    r["worst seed ratio"] = float(sr.min())
                    r["worst seed"] = "{} s{}".format(*sr.idxmin())
                    # how often this hash is >10% behind the best of the three hashes (per trace x seed)
                    fam = [CONFIGS[f"{name.rsplit(' ', 1)[0]} v{v}"] for v in (1, 3, 5)] \
                        if name.startswith(("prior art", "proposal")) else [c]
                    best = seed_bw.loc[ts, fam].max(axis=1)
                    r["seeds >10% behind best hash"] = int((seed_bw.loc[ts, c] < 0.9 * best).sum())
                wrows.append(r)
    pt, wt, st = pd.DataFrame(prow), pd.DataFrame(wrows), pd.DataFrame(srows)
    pt.to_csv(os.path.join(RES, "b4g_per_trace.csv"), index=False, float_format="%.3f")
    wt.to_csv(os.path.join(RES, "b4g_worlds.csv"), index=False, float_format="%.3f")
    st.to_csv(os.path.join(RES, "b4g_seed_spread.csv"), index=False, float_format="%.3f")

    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    show = ["channels", "world", "config", "geomean GBps"] + [cl for _, cl in CLASSES] + \
           ["all", "vs prior art v1", "vs proposal v1", "worst seed ratio", "seeds >10% behind best hash",
            "traces below oracle"]
    print(wt[show].round(3).to_string(index=False))
    print("\nMoE / decode-step traces, seed spread (min/max over seeds):")
    print(st[st.trace.str.startswith(("a4", "a5"))].round(3).to_string(index=False))
    b7 = b7_tables()
    if b7 is not None:
        print("\nB7 real traces, geomean vs oracle:")
        print(b7.round(3).to_string(index=False))
    fig(wt)


def b7_tables():
    rows = []
    cfgs = {"prior art v1": ("MOP4CLXORX", "ClosedCAP4"), "prior art v5": ("MOP4CLXORXN", "ClosedCAP4"),
            "proposal v1": ("KVX128", "Adaptive"), "proposal v5": ("KVX128N", "Adaptive")}
    for exp in ("b7c", "b7b"):
        df = load(exp)
        for ch in (1, 16):
            d = df[df.channels == ch]
            bw = d.pivot_table(index="trace_name", columns=["mapper", "policy"], values="bw_MBps") / 1e3
            base_cols = [(m, p) for m in BASE[ch] for p in FIXED]
            if any(c not in bw.columns for c in list(cfgs.values()) + base_cols):
                print(f"{exp} {ch} ch: v5 runs not complete yet")
                return None
            oracle = bw[base_cols].max(axis=1)
            groups = {"all": list(bw.index)}
            if exp == "b7c":
                groups = {"real, lock step": [t for t in bw.index if t.startswith("r_") and not t.endswith(DRIFT)],
                          "real, drift 2%": [t for t in bw.index if t.startswith("r_") and t.endswith(DRIFT)],
                          "synthetic twin, all": [t for t in bw.index if t.startswith("s_")]}
            for g, ts in groups.items():
                r = {"exp": exp, "channels": ch, "traces": g, "n": len(ts)}
                for n, c in cfgs.items():
                    r[n] = gm(bw.loc[ts, c] / oracle[ts])
                r["proposal v5 / v1"] = gm(bw.loc[ts, cfgs["proposal v5"]] / bw.loc[ts, cfgs["proposal v1"]])
                r["proposal v5 / prior art v1"] = gm(bw.loc[ts, cfgs["proposal v5"]] / bw.loc[ts, cfgs["prior art v1"]])
                rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "b4g_b7.csv"), index=False, float_format="%.3f")
    return out


def fig(wt):
    names = list(COLORS)
    cls = [cl for _, cl in CLASSES] + ["all"]
    f, axes = plt.subplots(2, 2, figsize=(14, 8.4), facecolor=SURFACE, sharey=True)
    for i, ch in enumerate((1, 16)):
        for j, world in enumerate(["lock step", "drift 2%"]):
            ax = axes[i, j]
            style(ax)
            d = wt[(wt.channels == ch) & (wt.world == world)].set_index("config")
            keep = [c for c in cls if np.isfinite(d.loc["best single baseline", c])]
            w = 0.8 / len(names)
            for k, n in enumerate(names):
                xs = np.arange(len(keep)) + (k - (len(names) - 1) / 2) * w
                ax.bar(xs, [d.loc[n, c] for c in keep], w, color=COLORS[n], edgecolor=SURFACE, linewidth=1,
                       label=n)
            ax.axhline(1.0, color=INK2, linewidth=0.8, linestyle="--")
            ax.set_xticks(range(len(keep)), keep)
            ax.set_yscale("log")
            ax.set_yticks([0.5, 0.75, 1, 1.5, 2, 3, 4, 6], ["0.5", "0.75", "1", "1.5", "2", "3", "4", "6"])
            ax.minorticks_off()
            ax.set_title(f"{ch} channel{'s' if ch > 1 else ''}, {world} ({int(d['n traces'].iloc[0])} traces)",
                         color=INK, fontsize=10, loc="left")
        axes[i, 0].set_ylabel("Geomean bandwidth vs oracle (log)", color=INK2, fontsize=9)
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=7.5, ncol=2)
    f.suptitle("B4g (HBM3, fresh seeds 24-26): non-linear row hash v5 vs linear v1 / v3",
               x=0.01, ha="left", color=INK, fontsize=11)
    f.tight_layout()
    path = os.path.join(RES, "b4g_worlds.png")
    f.savefig(path, dpi=160)
    print(path)


if __name__ == "__main__":
    main()
