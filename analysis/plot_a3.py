#!/usr/bin/env python3
"""A3 figures and summary table from results/partA_characterisation/a3_kv_batched_decode/results.csv.

  python plot_a3.py   -> results/partA_characterisation/a3_kv_batched_decode/{a3_heatmap.png, a3_vs_batch.png, a3_bank_heatmap.png,
                                     a3_window_spread.png, summary.csv, bank_stats.csv,
                                     window_spread.csv}

Figure 1: hit rate and bandwidth for every trace (order x interleave x batch)
against every mapper x policy.
Figure 2: bandwidth vs batch size, rows = read order, columns = row policy,
one colour per mapper; solid = 1 KB interleave, dashed = 256 B.
Figure 3: per-bank conflict rate from the offline in-order model
(sim/dram_model.py), whole-block reads, seed 0. Banks are laid out as rows =
pseudo-channel x SID, columns = bank group x bank; grey = bank never used.
Figure 4: bank-group units (PC x SID x BG, 16 in all) touched per window of 64
consecutive requests, from the offline model: short-term parallelism, which
the per-bank totals of Figure 3 cannot show.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (EMPTY, INK, INK2, MAPPERS, PEAK_GBPS, POLICIES, ROOT, SEQ, SERIES, SURFACE,
                    load, res_dir, style, summarize, table_heatmaps)

sys.path.insert(0, os.path.join(ROOT, "sim"))
from dram_model import rowbuffer, read_trace, window_spread  # noqa: E402

RES = res_dir("a3")
BATCHES = [1, 4, 16, 64]
ORDERS = ["whole", "per_head"]
KEYS = ["order", "interleave_bytes", "batch"]


def fig_vs_batch(s):
    fig, axes = plt.subplots(len(ORDERS), len(POLICIES), figsize=(12, 6.2), sharex=True, sharey=True,
                             facecolor=SURFACE)
    for r, o in enumerate(ORDERS):
        for c, pol in enumerate(POLICIES):
            ax = axes[r, c]
            style(ax, grid="both")
            for m, color in zip(MAPPERS, SERIES):
                for il, ls in ((1024, "-"), (256, "--")):
                    d = s[(s.order == o) & (s.policy == pol) & (s.mapper == m)
                          & ((s.interleave_bytes == il) | (s.batch == 1))].sort_values("batch")
                    ax.errorbar(d.batch, d.bw_MBps / 1000, yerr=d.bw_MBps_std / 1000, color=color, linestyle=ls,
                                marker="o", markersize=3.5, linewidth=1.6, capsize=2,
                                label=f"{m}, {il if il < 1024 else '1K'} B interleave")
            ax.set_xscale("log", base=2)
            ax.set_xticks(BATCHES, [str(b) for b in BATCHES])
            ax.set_ylim(0, PEAK_GBPS * 1.05)
            ax.set_title(f"{pol}, {'whole-block' if o == 'whole' else 'per-head'}", color=INK, fontsize=10, loc="left")
            if r == len(ORDERS) - 1:
                ax.set_xlabel("Batch size B (sequences)", color=INK2, fontsize=9)
            if c == 0:
                ax.set_ylabel("Bandwidth (GB/s)", color=INK2, fontsize=9)
    axes[0, -1].legend(loc="upper right", bbox_to_anchor=(1.0, 1.42), ncol=3, frameon=False, fontsize=7.5)
    fig.suptitle("A3 (HBM3): batched decode, KV reads of B interleaved sequences", x=0.01, ha="left",
                 color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, "a3_vs_batch.png")
    fig.savefig(path, dpi=160)
    return path


def fig_bank_heatmap():
    cases = [("B1_whole", "B = 1"), ("B64_whole", "B = 64, 1 KB interleave"),
             ("B64_whole_i256", "B = 64, 256 B interleave")]
    fig, axes = plt.subplots(len(MAPPERS), len(cases), figsize=(14, 6.4), facecolor=SURFACE,
                             gridspec_kw=dict(hspace=0.75, wspace=0.12))
    stats = []
    for j, (name, label) in enumerate(cases):
        addrs = read_trace(os.path.join(ROOT, "data", "traces", "a3", f"{name}_s0_r32.trace"))
        for i, m in enumerate(MAPPERS):
            tot, pb = rowbuffer(addrs, m)
            with np.errstate(invalid="ignore", divide="ignore"):
                rate = np.where(pb["accesses"] > 0, pb["conflicts"] / pb["accesses"], np.nan)
            stats.append({"trace": name, "mapper": m, **{k: round(float(v), 4) for k, v in tot.items()}})
            ax = axes[i, j]
            ax.set_facecolor(EMPTY)
            im = ax.imshow(rate.reshape(4, 16) * 100, cmap=SEQ, vmin=0, vmax=100, aspect="auto")
            ax.set_xticks([1.5, 5.5, 9.5, 13.5], [f"BG{g}" for g in range(4)], fontsize=7)
            ax.set_yticks(range(4), [f"PC{p} SID{s}" for p in range(2) for s in range(2)] if j == 0 else [],
                          fontsize=7)
            ax.tick_params(colors=INK2, length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            for x in (3.5, 7.5, 11.5):
                ax.axvline(x, color=SURFACE, linewidth=2)
            ax.set_title(f"{m}, {label}\nconflicts {tot['conflict_rate'] * 100:.0f}% · {tot['banks_used']} banks "
                         f"· max/mean load {tot['bank_imbalance']:.1f}", color=INK, fontsize=8, loc="left")
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label("Conflicts / accesses in bank (%)", color=INK2, fontsize=8)
    cb.ax.tick_params(colors=INK2, labelsize=7)
    cb.outline.set_visible(False)
    fig.suptitle("A3: per-bank conflict rate (offline in-order open-page model, whole-block, seed 0)",
                 x=0.01, ha="left", color=INK, fontsize=11)
    path = os.path.join(RES, "a3_bank_heatmap.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    stats = pd.DataFrame(stats)
    stats.to_csv(os.path.join(RES, "bank_stats.csv"), index=False)
    return path, stats


def fig_window_spread():
    """Bank-group units touched per 64-request window vs batch size (offline model, seed 0)."""
    rows = []
    for o in ORDERS:
        for b in BATCHES:
            for il in (1024, 256):
                if b == 1 and il == 256:
                    continue
                name = f"B{b}_{o}" + ("_i256" if il == 256 else "")
                path = os.path.join(ROOT, "data", "traces", "a3", f"{name}_s0_r32.trace")
                if not os.path.exists(path):
                    continue
                a = read_trace(path)
                for m in MAPPERS:
                    rows.append({"order": o, "batch": b, "interleave_bytes": il, "mapper": m,
                                 **window_spread(a, m)})
    w = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, len(ORDERS), figsize=(11, 3.8), sharey=True, facecolor=SURFACE)
    for ax, o in zip(axes, ORDERS):
        style(ax, grid="both")
        for m, color in zip(MAPPERS, SERIES):
            for il, ls in ((1024, "-"), (256, "--")):
                d = w[(w.order == o) & (w.mapper == m) & ((w.interleave_bytes == il) | (w.batch == 1))]
                d = d.sort_values("batch")
                ax.plot(d.batch, d.bg_units_per_window, color=color, linestyle=ls, marker="o", markersize=3.5,
                        linewidth=1.6, label=f"{m}, {il if il < 1024 else '1K'} B interleave")
        ax.set_xscale("log", base=2)
        ax.set_xticks(BATCHES, [str(b) for b in BATCHES])
        ax.set_ylim(0, 17)
        ax.set_xlabel("Batch size B (sequences)", color=INK2, fontsize=9)
        ax.set_title("whole-block" if o == "whole" else "per-head", color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("Bank-group units touched\nper 64 requests (of 16)", color=INK2, fontsize=9)
    axes[-1].legend(loc="upper right", bbox_to_anchor=(1.0, 1.36), ncol=2, frameon=False, fontsize=7.5)
    fig.suptitle("A3: short-term bank-group spread (offline model, seed 0)", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, "a3_window_spread.png")
    fig.savefig(path, dpi=160)
    w.to_csv(os.path.join(RES, "window_spread.csv"), index=False, float_format="%.3f")
    return path, w


def main():
    df = load("a3")
    df["interleave_bytes"] = df.interleave_bytes.fillna(1024).astype(int) if "interleave_bytes" in df else 1024
    s = summarize(df, KEYS + ["mapper", "policy"])
    s["order"] = pd.Categorical(s.order, ORDERS)
    s = s.sort_values(["order", "interleave_bytes", "batch", "mapper", "policy"], ascending=[True, False, True, True, True])
    s["order"] = s.order.astype(str)
    s.to_csv(os.path.join(RES, "summary.csv"), index=False, float_format="%.4f")
    print(table_heatmaps(s, KEYS, lambda r: f"{r[0]} B={r[2]}" + ("" if r[2] == 1 else f" ({r[1]} B il.)"),
                         "A3 (HBM3): batched decode KV reads", os.path.join(RES, "a3_heatmap.png")))
    print(fig_vs_batch(s))
    path, stats = fig_bank_heatmap()
    print(path)
    wpath, w = fig_window_spread()
    print(wpath)
    pd.set_option("display.width", 200)
    print(s[KEYS + ["mapper", "policy", "hit_rate", "conflict_rate", "bw_MBps", "bw_MBps_std"]]
          .round(3).to_string(index=False))
    print(stats.to_string(index=False))
    print(w.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
