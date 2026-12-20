#!/usr/bin/env python3
"""B4h: per-channel 512 B run (KVX512) at 16 channels, fresh seeds 27-29, + B7 real traces.

  python plot_b4h.py  -> results/partB_proposal/b4h_run_size_16ch/{b4h_per_trace.csv, b4h_worlds.csv, b4h_b7.csv, b4h_worlds.png}

KVX512 was chosen in the B4h dev screen (seeds 18-20, notes/log.md); KVX512H (v3
hash) is the pre-declared variant. Oracle per trace: best of RoBaRaCoCh / MOP4CLXOR
with 32 B or 256 B channel interleave x 5 fixed policies.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import INK, INK2, SURFACE, load, res_dir, style
from plot_b4b import CLASSES, DRIFT, FIXED, base_of, cls_of, gm

RES = res_dir("b4h")
BASE = ["RoBaRaCoCh", "MOP4CLXOR", "RoBaRaCoCh.I256", "MOP4CLXOR.I256"]
CONFIGS = {
    "best single baseline": ("MOP4CLXOR", "ClosedCAP4"),
    "prior art v1": ("MOP4CLXORX", "ClosedCAP4"),
    "prior art v3": ("MOP4CLXORXH", "ClosedCAP4"),
    "KVX128 v1": ("KVX128", "Adaptive"),
    "KVX128 v3": ("KVX128H", "Adaptive"),
    "KVX512 v1": ("KVX512", "Adaptive"),
    "KVX512 v3": ("KVX512H", "Adaptive"),
}
COLORS = {"best single baseline": "#d3d1c9", "prior art v1": "#8c8a83", "KVX128 v1": "#f4b49a",
          "KVX128 v3": "#eb6834", "KVX512 v1": "#9ec5f4", "KVX512 v3": "#2a78d6"}


def oracle_of(bw):
    cols = [(m, p) for m in BASE for p in FIXED]
    return bw[cols].max(axis=1), bw[cols].idxmax(axis=1)


def main():
    df = load("b4h")
    df = df[df.channels == 16]
    seed_bw = df.pivot_table(index=["trace_name", "seed"], columns=["mapper", "policy"], values="bw_MBps") / 1e3
    bw = seed_bw.groupby(level=0).mean()
    need = list(CONFIGS.values()) + [(m, p) for m in BASE for p in FIXED]
    missing = [c for c in need if c not in bw.columns]
    if missing or bw[need].isna().any().any():
        raise SystemExit(f"results incomplete; missing {missing}")
    oracle, ocol = oracle_of(bw)
    seed_oracle = pd.Series([seed_bw.loc[(t, s), ocol[t]] for t, s in seed_bw.index], index=seed_bw.index)
    seed_ratio = seed_bw.div(seed_oracle, axis=0)
    traces = sorted(bw.index, key=lambda t: (t.endswith(DRIFT), t.split("_", 1)[0], t))
    pt = pd.DataFrame([{"trace": t, "class": cls_of(t), "oracle_cfg": "/".join(ocol[t]), "oracle": oracle[t],
                        **{n: bw.loc[t, c] for n, c in CONFIGS.items()}} for t in traces])
    pt.to_csv(os.path.join(RES, "b4h_per_trace.csv"), index=False, float_format="%.3f")
    multi = [t for t in traces if t.endswith(DRIFT)]
    worlds = {"lock step": [t for t in traces if not t.endswith(DRIFT)],
              "lock step MS": [base_of(t) for t in multi], "drift 2%": multi}
    rows = []
    for w, ts in worlds.items():
        for name, c in [("oracle baseline", None)] + list(CONFIGS.items()):
            s = oracle if c is None else bw[c]
            r = {"world": w, "config": name, "n traces": len(ts), "geomean GBps": gm(s[ts])}
            for _, cl in CLASSES + [("all", "all")]:
                idx = [t for t in ts if cl == "all" or cls_of(t) == cl]
                r[cl] = gm(s[idx] / oracle[idx]) if idx else np.nan
            r["vs prior art v1"] = gm(s[ts] / bw.loc[ts, CONFIGS["prior art v1"]])
            r["vs KVX128 v1"] = gm(s[ts] / bw.loc[ts, CONFIGS["KVX128 v1"]])
            ratio = s[ts] / oracle[ts]
            r["worst trace"], r["worst trace ratio"] = ratio.idxmin(), float(ratio.min())
            r["traces below oracle"] = int((ratio < 0.99).sum())
            if c is not None:
                r["worst seed ratio"] = float(seed_ratio.loc[ts, c].min())
            rows.append(r)
    wt = pd.DataFrame(rows)
    wt.to_csv(os.path.join(RES, "b4h_worlds.csv"), index=False, float_format="%.3f")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    show = ["world", "config", "geomean GBps"] + [cl for _, cl in CLASSES] + \
           ["all", "vs prior art v1", "vs KVX128 v1", "worst trace ratio", "worst seed ratio", "traces below oracle"]
    print(wt[show].round(3).to_string(index=False))
    print()
    print(pt[["trace", "oracle"] + list(CONFIGS)].round(1).to_string(index=False))
    b7 = b7_tables()
    print("\nB7 real traces, 16 channels, geomean vs oracle:")
    print(b7.round(3).to_string(index=False))
    fig(wt)


def b7_tables():
    cfgs = {"prior art v1": ("MOP4CLXORX", "ClosedCAP4"), "KVX128 v1": ("KVX128", "Adaptive"),
            "KVX512 v1": ("KVX512", "Adaptive"), "KVX512 v3": ("KVX512H", "Adaptive")}
    rows = []
    for exp in ("b7c", "b7b"):
        d = load(exp)
        d = d[d.channels == 16]
        bw = d.pivot_table(index="trace_name", columns=["mapper", "policy"], values="bw_MBps") / 1e3
        oracle, _ = oracle_of(bw)
        if exp == "b7c":
            groups = {"real, lock step": [t for t in bw.index if t.startswith("r_") and not t.endswith(DRIFT)],
                      "real, drift 2%": [t for t in bw.index if t.startswith("r_") and t.endswith(DRIFT)],
                      "synthetic twin": [t for t in bw.index if t.startswith("s_")]}
        else:
            groups = {"attention": [t for t in bw.index if "attn" in t],
                      "MoE GEMMs": [t for t in bw.index if "moe" in t], "all": list(bw.index)}
        for g, ts in groups.items():
            r = {"exp": exp, "traces": g, "n": len(ts)}
            r.update({n: gm(bw.loc[ts, c] / oracle[ts]) for n, c in cfgs.items()})
            r["KVX512 / KVX128"] = gm(bw.loc[ts, cfgs["KVX512 v1"]] / bw.loc[ts, cfgs["KVX128 v1"]])
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "b4h_b7.csv"), index=False, float_format="%.3f")
    return out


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
    f.suptitle("B4h (HBM3 x 16 channels, fresh seeds 27-29): per-channel 512 B run vs 128 B",
               x=0.01, ha="left", color=INK, fontsize=11)
    f.tight_layout()
    path = os.path.join(RES, "b4h_worlds.png")
    f.savefig(path, dpi=160)
    print(path)


if __name__ == "__main__":
    main()
