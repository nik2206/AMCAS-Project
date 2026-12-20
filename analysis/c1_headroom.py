"""C1: headroom for a better row policy, from data we already have (no new runs).

  python c1_headroom.py  -> results/partC_row_predictors/c1_headroom_existing_data/
                            {c1_groups.csv, c1_per_trace.csv, c1_a0_closes.csv}

Question (run plan v2, Phase 1): on the KVX128 mapping, how far is A0 (AdaptiveCAP,
policy "Adaptive") from the Level 1 policy oracle, i.e. the best fixed policy chosen
per trace after the fact? Little room here means a smarter policy must win from
variation *inside* a trace, which only the look-ahead oracle (C3) can measure.

Data (mapper KVX128, v1 hash, HBM3):
  B4b  1 ch, 41 traces (25 lock step + 16 at 2% drift), seeds 3-5, 5 fixed + A0 + A0-2
  B2   1 ch, 25 lock-step traces, seeds 0-2, same policies (independent replication)
  B4d 16 ch, 41 traces, seeds 12-14, only CAP4 + A0 + A0-2 (partial: no CAP8/16/Open)

Definitions, per trace, ratios computed per seed before any averaging:
  best fixed (per trace): the fixed policy with the highest seed-mean bandwidth on that
      trace, then used on every seed (same rule as BPT). Ratio = its bandwidth / A0's.
  best fixed (per seed): best fixed policy picked separately per seed (optimistic).
  best existing: the same per-trace pick over fixed policies + A0-2 (a perfect selector
      among everything we already have).
Geometric mean over seeds per trace, then over traces.
"""
import os

import numpy as np
import pandas as pd

from common import load, res_dir
from plot_b4b import DRIFT, cls_of, gm

OUT = os.path.join(os.path.dirname(res_dir("b8")).replace("partB_proposal", "partC_row_predictors"),
                   "c1_headroom_existing_data")
FIXED = ["Open", "Closed", "ClosedCAP4", "ClosedCAP8", "ClosedCAP16"]
A0, A02 = "Adaptive", "Adaptive2_16"
DATASETS = [("B4b 1 ch", "b4b", 1), ("B2 1 ch", "b2", 1), ("B4d 16 ch (CAP4 only)", "b4d", 16)]


def per_trace(df, fixed):
    """Per-trace, per-seed ratios vs A0 on KVX128."""
    k = df[(df.mapper == "KVX128") & df.policy.isin(fixed + [A0, A02])]
    bw = k.pivot_table(index=["trace_name", "seed"], columns="policy", values="bw_MBps")
    fixed = [p for p in fixed if p in bw.columns]
    mean = bw.groupby(level=0).mean()
    pick = mean[fixed].idxmax(axis=1)
    pick_all = mean[fixed + [A02]].idxmax(axis=1)
    rows = []
    for t in mean.index:
        s = bw.loc[t]
        rows.append({
            "trace": t, "world": "drift 2%" if t.endswith(DRIFT) else "lock step", "class": cls_of(t),
            "best_fixed_policy": pick[t],
            "best_fixed_vs_A0": gm(s[pick[t]] / s[A0]),
            "best_fixed_per_seed_vs_A0": gm(s[fixed].max(axis=1) / s[A0]),
            "best_existing_policy": pick_all[t],
            "best_existing_vs_A0": gm(s[pick_all[t]] / s[A0]),
            "A0-2_vs_A0": gm(s[A02] / s[A0]),
            "CAP4_vs_A0": gm(s["ClosedCAP4"] / s[A0]),
            "A0_GBps": float(s[A0].mean() / 1e3),
        })
    return pd.DataFrame(rows)


def closes(df):
    """A0's own counters: how often a cap close was premature (same row reopened next)."""
    k = df[(df.mapper == "KVX128") & (df.policy == A0)].copy()
    tot = k.pol_policy_close_by_level.astype(str).str.split("|").apply(lambda v: sum(int(x) for x in v))
    k["policy_closes"] = tot
    g = k.groupby("trace_name")[["policy_closes", "pol_premature", "pol_confirmed", "pol_early_close"]].sum()
    g["premature_share"] = g.pol_premature / g.policy_closes.replace(0, np.nan)
    return g.reset_index()


def main():
    os.makedirs(OUT, exist_ok=True)
    groups, traces, cl = [], [], []
    for label, exp, ch in DATASETS:
        df = load(exp)
        pt = per_trace(df, FIXED)
        pt.insert(0, "dataset", label)
        traces.append(pt)
        c = closes(df)
        c.insert(0, "dataset", label)
        cl.append(c)
        for w in ["lock step", "drift 2%", "all"]:
            g = pt if w == "all" else pt[pt.world == w]
            if g.empty:
                continue
            groups.append({
                "dataset": label, "channels": ch, "world": w, "traces": len(g),
                "best_fixed_vs_A0": gm(g.best_fixed_vs_A0),
                "best_fixed_per_seed_vs_A0": gm(g.best_fixed_per_seed_vs_A0),
                "best_existing_vs_A0": gm(g.best_existing_vs_A0),
                "A0-2_vs_A0": gm(g["A0-2_vs_A0"]),
                "CAP4_vs_A0": gm(g.CAP4_vs_A0),
                "traces_fixed_beats_A0_by_3pct": int((g.best_fixed_vs_A0 > 1.03).sum()),
                "traces_A0_beats_fixed_by_3pct": int((g.best_fixed_vs_A0 < 1 / 1.03).sum()),
                "max_best_fixed_vs_A0": float(g.best_fixed_vs_A0.max()),
                "max_trace": g.loc[g.best_fixed_vs_A0.idxmax(), "trace"],
            })
    gt, tt, ct = pd.DataFrame(groups), pd.concat(traces), pd.concat(cl)
    gt.to_csv(os.path.join(OUT, "c1_groups.csv"), index=False, float_format="%.4f")
    tt.to_csv(os.path.join(OUT, "c1_per_trace.csv"), index=False, float_format="%.4f")
    ct.to_csv(os.path.join(OUT, "c1_a0_closes.csv"), index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(gt.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    main_set = tt[tt.dataset == "B4b 1 ch"].sort_values("best_fixed_vs_A0", ascending=False)
    print("\nB4b 1 ch, traces where the best fixed policy beats A0 most / least:")
    cols = ["trace", "best_fixed_policy", "best_fixed_vs_A0", "best_fixed_per_seed_vs_A0", "A0-2_vs_A0", "A0_GBps"]
    print(main_set[cols].head(8).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(main_set[cols].tail(5).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
