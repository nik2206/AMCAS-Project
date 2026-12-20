#!/usr/bin/env python3
"""B1 Ramulator check: candidate mappings vs baselines on representative traces.

  python plot_b1.py   -> results/partB_proposal/b1_candidate_mappings/{b1_best.png, b1_fixed.csv, summary.csv}

Figure: per trace, bandwidth of every mapper under its best policy (label =
that policy), with the channel peak dashed.
Table b1_fixed.csv: every fixed (mapper, policy) pair used for *all* traces,
scored by its geometric-mean speedup over (a) the best single baseline
configuration and (b) the per-trace oracle baseline (best baseline mapper and
policy chosen separately for each trace).
Table b1_adaptive.csv: each mapper with its policy chosen per trace, from all
five policies (upper bound for an adaptive policy) or from {CAP4, CAP16} only
(a two-mode policy), against the same two references. The *X controls are
baselines + row hash (permutation-based interleaving), not baselines.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import INK, INK2, PEAK_GBPS, SURFACE, load, res_dir, style

RES = res_dir("b1")
BASE = ["RoBaRaCoCh", "MOP4CLXOR"]
TRACE_ORDER = ["seq", "rand", "kv_whole", "kv_per_head", "batch64_whole_1K", "batch64_whole_256",
               "moe_e64_t16", "mixed_serial_B16", "mixed_overlap_B16"]
# Baselines in neutral greys, candidates in the categorical blues/oranges/greens.
COLORS = {"RoBaRaCoCh": "#d3d1c9", "MOP4CLXOR": "#b4b2a9", "RoBaRaCoChX": "#8c8a83", "MOP4CLXORX": "#5f5e58",
          "KV256": "#cde2fb", "KVC256": "#86b6ef", "KVX128": "#eb6834", "KVX256": "#2a78d6", "KVX512": "#1baf7a"}


def fixed_scores(df):
    bw = df.pivot_table(index="trace_name", columns=["mapper", "policy"], values="bw_MBps")
    base_cols = [c for c in bw.columns if c[0] in BASE]
    best_single = max(base_cols, key=lambda c: np.exp(np.log(bw[c]).mean()))
    oracle = bw[base_cols].max(axis=1)
    rows = []
    for c in bw.columns:
        rows.append({"mapper": c[0], "policy": c[1],
                     "geomean_vs_best_single": np.exp(np.log(bw[c] / bw[best_single]).mean()),
                     "geomean_vs_oracle": np.exp(np.log(bw[c] / oracle).mean()),
                     "worst_vs_oracle": (bw[c] / oracle).min(),
                     "worst_trace": (bw[c] / oracle).idxmin()})
    out = pd.DataFrame(rows).sort_values("geomean_vs_oracle", ascending=False)
    return out, best_single, bw, oracle


def adaptive_scores(bw, oracle, best_single):
    gm = lambda x: float(np.exp(np.log(x).mean()))
    rows = []
    for m in dict.fromkeys(c[0] for c in bw.columns):
        cols = [c for c in bw.columns if c[0] == m]
        two = [c for c in cols if c[1] in ("ClosedCAP4", "ClosedCAP16")]
        best, best2 = bw[cols].max(axis=1), bw[two].max(axis=1)
        rows.append({"mapper": m,
                     "any_policy_vs_oracle": gm(best / oracle), "any_policy_vs_best_single": gm(best / bw[best_single]),
                     "any_policy_worst_vs_oracle": (best / oracle).min(),
                     "cap4_or_16_vs_oracle": gm(best2 / oracle), "cap4_or_16_vs_best_single": gm(best2 / bw[best_single])})
    return pd.DataFrame(rows).sort_values("any_policy_vs_oracle", ascending=False)


def fig_best(df, mappers):
    best = df.loc[df.groupby(["trace_name", "mapper"]).bw_MBps.idxmax()].set_index(["trace_name", "mapper"])
    traces = [t for t in TRACE_ORDER if t in df.trace_name.unique()]
    fig, ax = plt.subplots(figsize=(14, 4.4), facecolor=SURFACE)
    style(ax)
    w = 0.8 / len(mappers)
    for j, m in enumerate(mappers):
        xs = np.arange(len(traces)) + (j - (len(mappers) - 1) / 2) * w
        ys = [best.loc[(t, m), "bw_MBps"] / 1000 for t in traces]
        ax.bar(xs, ys, w, color=COLORS.get(m, INK2), edgecolor=SURFACE, linewidth=1, label=m)
        for x, t, y in zip(xs, traces, ys):
            p = best.loc[(t, m), "policy"].replace("ClosedCAP", "C").replace("Closed", "C1")
            ax.text(x, y + 0.5, p, ha="center", va="bottom", fontsize=5.5, color=INK2, rotation=90)
    ax.axhline(PEAK_GBPS, color=INK2, linestyle="--", linewidth=0.8)
    ax.set_xticks(range(len(traces)), [t.replace("_", " ") for t in traces], fontsize=8)
    ax.set_ylim(0, PEAK_GBPS * 1.08)
    ax.set_ylabel("Bandwidth (GB/s), best policy", color=INK2, fontsize=9)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.2), ncol=(len(mappers) + 1) // 2, frameon=False, fontsize=8)
    fig.suptitle("B1 (HBM3, Ramulator, seed 0): candidates vs baselines, each at its best policy "
                 "(label: O = Open, Cn = ClosedCAPn)", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, "b1_best.png")
    fig.savefig(path, dpi=160)
    return path


def main():
    df = load("b1")
    df.to_csv(os.path.join(RES, "summary.csv"), index=False)
    mappers = [m for m in COLORS if m in df.mapper.unique()]
    print(fig_best(df, mappers))
    scores, best_single, bw, oracle = fixed_scores(df)
    scores.to_csv(os.path.join(RES, "b1_fixed.csv"), index=False, float_format="%.3f")
    pd.set_option("display.width", 200)
    print(f"best single baseline config: {best_single}")
    print(scores.head(15).round(3).to_string(index=False))
    ad = adaptive_scores(bw, oracle, best_single)
    ad.to_csv(os.path.join(RES, "b1_adaptive.csv"), index=False, float_format="%.3f")
    print("\npolicy chosen per trace (adaptive upper bound / two-mode CAP4|CAP16):")
    print(ad.round(3).to_string(index=False))
    print("\nGB/s per trace: oracle baseline, best single baseline, top-3 fixed configs")
    top = [tuple(r) for r in scores[["mapper", "policy"]].head(3).values]
    tab = pd.DataFrame({"oracle_base": oracle / 1000, f"{best_single}": bw[best_single] / 1000,
                        **{f"{m}/{p}": bw[(m, p)] / 1000 for m, p in top}}).loc[
        [t for t in TRACE_ORDER if t in bw.index]]
    print(tab.round(1).to_string())


if __name__ == "__main__":
    main()
