"""Stage A (C4a) and Stage B (C4b) summaries (Part C, run plan v3 section 6).

  python analysis/c4ab_summary.py
    reads  results/partC_row_predictors/c4a_stageA_policies/results.csv
           results/partC_row_predictors/c4b_stageB_mappings/results.csv
    writes c4a_summary.csv, c4a_by_class.csv, c4a_per_trace.csv   (Stage A folder)
           c4b_summary.csv                                        (Stage B folder)

Bandwidth ratios are paired (same trace, seed, channel count, mapping) and averaged as geometric
means over traces and seeds. Headroom = max(Oracle, OraclePRE). "Reference" = KVX128 at 1 ch,
LA at 16 ch (KVP128 on split per-head KV traces, KVX128 elsewhere).
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import sweep  # noqa: E402

NAMES = {"ClosedCAP4": "CAP4", "PA0": "A0", "PA1_4_32": "A1-32", "PA1P_4_32": "A1P-32", "PA6_4_32": "A6",
         "PA7_4_32": "A7", "PA7N_4_32": "A7N", "Oracle": "Oracle", "OraclePRE": "OraclePRE"}
KEY = ["trace_name", "seed", "channels", "mapper"]


def gm(x):
    x = np.asarray(x, dtype=float)
    return float(np.exp(np.log(x).mean())) if len(x) else np.nan


def trace_class(t):
    c = {"a0": "sanity (seq/rand)", "a1": "chunked", "a2": "KV single seq", "a3": "KV batched decode",
         "a4": "MoE expert fetch", "a5": "mixed decode step"}[t[:2]]
    return c + (" (drift)" if t.endswith("_dr02") else "")


def ratios(d):
    """Wide table: bandwidth / A0 per job, plus the headroom column."""
    p = d.pivot_table(index=KEY, columns="policy", values="bw_MBps")
    r = p.div(p["PA0"], axis=0).rename(columns=NAMES)
    r["headroom"] = r[["Oracle", "OraclePRE"]].max(axis=1)
    return r.drop(columns=["Oracle", "OraclePRE"])


def main():
    da = pd.read_csv(os.path.join(sweep.find_res_dir("c4a"), "results.csv"))
    out_a = sweep.find_res_dir("c4a")
    ra = ratios(da)
    pols = [c for c in ra.columns if c != "A0"]

    rows = []
    for ch, g in ra.groupby(level="channels"):
        for pol in pols:
            x = g[pol]
            rows.append({"channels": ch, "policy": pol, "geomean_vs_A0": gm(x), "min": x.min(), "max": x.max(),
                         "traces_win_3pct": int((x.groupby(level="trace_name").apply(gm) >= 1.03).sum()),
                         "traces_lose_3pct": int((x.groupby(level="trace_name").apply(gm) <= 0.97).sum())})
    sa = pd.DataFrame(rows)
    sa.to_csv(os.path.join(out_a, "c4a_summary.csv"), index=False, float_format="%.4f")

    pt = ra.groupby(level=["channels", "trace_name"]).agg(gm)
    pt.to_csv(os.path.join(out_a, "c4a_per_trace.csv"), float_format="%.4f")
    cls = pt.reset_index()
    cls["class"] = cls.trace_name.map(trace_class)
    bc = cls.groupby(["channels", "class"])[pols].agg(gm)
    bc.to_csv(os.path.join(out_a, "c4a_by_class.csv"), float_format="%.4f")

    pd.set_option("display.width", 220)
    print("=== Stage A: geomean bandwidth vs A0 (traces with >=3% win / loss)")
    print(sa.pivot(index="policy", columns="channels", values="geomean_vs_A0").loc[pols].round(3).to_string())
    print(sa.pivot(index="policy", columns="channels", values="traces_win_3pct").loc[pols].to_string())
    print(sa.pivot(index="policy", columns="channels", values="traces_lose_3pct").loc[pols].to_string())
    print("\n=== Stage A by class")
    print(bc.round(3).to_string())

    db = pd.read_csv(os.path.join(sweep.find_res_dir("c4b"), "results.csv"))
    out_b = sweep.find_res_dir("c4b")
    rb = ratios(db)
    pb = [c for c in rb.columns if c != "A0"]
    # Each mapping+policy also vs the Stage A reference (KVX128/LA + A0), same trace/seed/channels.
    ref = da[da.policy == "PA0"].set_index(["trace_name", "seed", "channels"]).bw_MBps
    rows = []
    for (ch, m), g in db.groupby(["channels", "mapper"]):
        rr = rb.xs((ch, m), level=("channels", "mapper"))
        for pol in ["CAP4", "A0"] + [p for p in pb if p not in ("CAP4", "headroom")] + ["headroom"]:
            row = {"channels": ch, "mapper": m, "policy": pol, "vs_A0_same_mapping": gm(rr[pol]) if pol != "A0" else 1.0}
            if pol != "headroom":
                src = {v: k for k, v in NAMES.items()}[pol]
                x = g[g.policy == src].set_index(["trace_name", "seed", "channels"]).bw_MBps
                row["vs_reference_A0"] = gm(x / ref.reindex(x.index))
            rows.append(row)
    sb = pd.DataFrame(rows)
    sb.to_csv(os.path.join(out_b, "c4b_summary.csv"), index=False, float_format="%.4f")
    print("\n=== Stage B: geomean vs A0 on the same mapping")
    print(sb.pivot_table(index="policy", columns=["channels", "mapper"], values="vs_A0_same_mapping").round(3).to_string())
    print("\n=== Stage B: geomean vs the reference design (KVX128 / LA + A0)")
    print(sb.pivot_table(index="policy", columns=["channels", "mapper"], values="vs_reference_A0").round(3).to_string())


if __name__ == "__main__":
    main()
