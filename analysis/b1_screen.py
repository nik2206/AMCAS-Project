#!/usr/bin/env python3
"""B1 offline screen: every mapper (baselines + KV/KVX candidates) on
representative A0-A5 traces (seed 0), using the offline model only.

  python b1_screen.py          -> results/partB_proposal/b1_candidate_mappings/{screen.csv, b1_screen.png}

Metrics per (trace, mapper):
  hit      in-order open-page hit rate (locality)
  bg_units bank-group units (of 16) touched per 64 consecutive requests
           (short-term parallelism; lock-step aliasing shows up here)
  pcs      pseudo-channels (of 2) touched per 64 requests
Neither is bandwidth: this only ranks candidates for the Ramulator check.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import INK, ROOT, SURFACE, heatmap, res_dir

sys.path.insert(0, os.path.join(ROOT, "sim"))
import dram_model as dm  # noqa: E402

RES = res_dir("b1")
TRACES = [  # (label, experiment, trace name)
    ("A0 seq", "a0", "seq"),
    ("A0 rand", "a0", "rand"),
    ("A1 C=256", "a1", "c256"),
    ("A1 C=4K", "a1", "c4K"),
    ("A2 whole", "a2", "b16_scattered_whole"),
    ("A2 per-head", "a2", "b16_scattered_per_head"),
    ("A3 B64 whole 1K", "a3", "B64_whole"),
    ("A3 B64 whole 256", "a3", "B64_whole_i256"),
    ("A3 B64 head 256", "a3", "B64_per_head_i256"),
    ("A4 E8 T1", "a4", "e8k2_t1_uniform"),
    ("A4 E64 T16", "a4", "e64k8_t16_uniform"),
    ("A5 serial B16", "a5", "serial_B16_ctx1K"),
    ("A5 overlap B16", "a5", "overlap_B16_ctx1K"),
    ("A5 serial B16 256", "a5", "serial_B16_ctx1K_i256"),
    ("A5 overlap B64", "a5", "overlap_B64_ctx1K"),
]


def main():
    os.makedirs(RES, exist_ok=True)
    rows = []
    for label, exp, name in TRACES:
        path = os.path.join(ROOT, "data", "traces", exp, f"{name}_s0_r32.trace")
        if not os.path.exists(path):
            print(f"skip {label}: {path} missing")
            continue
        a = dm.read_trace(path)
        for m in dm.MAPPERS:
            tot, _ = dm.rowbuffer(a, m)
            w = dm.window_spread(a, m)
            rows.append({"trace": label, "mapper": m, "hit": tot["hit_rate"],
                         "bg_units": w["bg_units_per_window"], "pcs": w["pcs_per_window"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "screen.csv"), index=False, float_format="%.4f")

    labels = [t for t, _, _ in TRACES if t in set(df.trace)]
    mappers = list(dm.MAPPERS)
    piv = lambda col: df.pivot(index="trace", columns="mapper", values=col).loc[labels, mappers].values
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.36 * len(labels) + 2.4), facecolor=SURFACE)
    heatmap(axes[0], piv("hit") * 100, labels, mappers, 100, "{:.0f}", "In-order hit rate (%)")
    heatmap(axes[1], piv("bg_units"), labels, mappers, 16, "{:.1f}", "Bank-group units per 64 requests (of 16)")
    axes[1].set_yticks([])
    for ax in axes:  # separate baselines from candidates
        ax.axvline(len(dm.BASELINES) - 0.5, color=SURFACE, linewidth=4)
    fig.suptitle("B1: offline screen of candidate mappings (seed 0)", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    path = os.path.join(RES, "b1_screen.png")
    fig.savefig(path, dpi=160)
    print(path)
    pd.set_option("display.width", 250)
    for col in ("hit", "bg_units"):
        print(f"\n{col}:")
        print(df.pivot(index="trace", columns="mapper", values=col).loc[labels, mappers].round(2).to_string())


if __name__ == "__main__":
    main()
