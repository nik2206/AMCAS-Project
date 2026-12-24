"""Stage D (C4d) summary: the frozen candidates on held-out seeds 36-38 (run plan v3 sections 6-7).

  python analysis/c4d_heldout.py
    reads  results/partC_row_predictors/c4d_stageD_heldout/results.csv
           results/partC_row_predictors/c4a_stageA_policies/results.csv   (dev seeds, for comparison)
    writes c4d_setups.csv     per setup and channel count: geomean vs reference, groups, worst trace,
                              seed spread, adoption verdict, and the Stage A (dev) value where it exists
           c4d_by_class.csv   per setup, channel count and trace class
           c4d_per_trace.csv  per trace

Setups (frozen after Stage C):
  1 ch:  A0 (reference, KVX128), A1P-32, A6, A6-SEP, RA128 + A0 (RA128 on traces with weight regions,
         KVX128 elsewhere), Oracle (max of Oracle / OraclePRE)
  16 ch: A0 on LA (reference; LA = KVP128 on split per-head KV traces, KVX128 elsewhere), A1P-32, A6,
         A6-SEP, LA-R2 + A6-SEP (RPX128 on the 4 split Stage C traces, LA elsewhere), Oracle
Groups for the adoption rule: lock step vs 2% drift (the Stage C traces count as drift), per channel
count. Rule: mean over groups >= +2%, no group below -1%, worst trace >= 0.95x, gain > seed spread.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import sweep  # noqa: E402

KEY = ["trace_name", "seed"]


def gm(x):
    x = np.asarray(x, dtype=float)
    return float(np.exp(np.log(x).mean())) if len(x) else np.nan


def world(t):
    return "drift" if t.endswith("_dr02") or t.startswith("c4c_") else "lock step"


def trace_class(t):
    if t.startswith("c4c_"):
        return "Stage C mixed (regions)"
    return {"a0": "sanity", "a1": "chunked", "a2": "KV single seq", "a3": "KV batched", "a4": "MoE",
            "a5": "mixed decode"}[t[:2]]


def setups(d, ch):
    """{setup name: bandwidth Series indexed by (trace, seed)} for one channel count."""
    x = d[d.channels == ch]
    by = {(m, p): g.set_index(KEY).bw_MBps for (m, p), g in x.groupby(["mapper", "policy"])}

    def pick(pol, override=None):
        # the reference mapping per trace (KVX128 or KVP128 at 16 ch), optionally replaced by `override`
        parts = []
        for m in ("KVX128", "KVP128"):
            if (m, pol) in by:
                parts.append(by[(m, pol)])
        if not parts:
            return pd.Series(dtype=float)
        s = pd.concat(parts)
        if override is not None:
            s = s.drop(override.index, errors="ignore")
            s = pd.concat([s, override])
        return s.sort_index()

    out = {"A0": pick("PA0"), "A1P-32": pick("PA1P_4_32"), "A6": pick("PA6_4_32"), "A6-SEP": pick("PA6_4_32-SEP")}
    orc = pd.concat([pick("Oracle"), pick("OraclePRE")], axis=1).max(axis=1)
    if ch == 1 and ("RA128", "PA0") in by:
        out["RA128 + A0"] = pick("PA0", by.get(("RA128", "PA0")))
    elif ("RPX128", "PA6_4_32-SEP") in by:
        out["LA-R2 + A6-SEP"] = pick("PA6_4_32-SEP", by.get(("RPX128", "PA6_4_32-SEP")))
        r2o = pd.concat([by.get(("RPX128", "Oracle")), by.get(("RPX128", "OraclePRE"))], axis=1).max(axis=1)
        orc = pd.concat([orc.drop(r2o.index, errors="ignore"), pd.concat([orc.reindex(r2o.index), r2o], axis=1).max(axis=1)])
    out["Oracle"] = orc.sort_index()
    return out


def main():
    out = sweep.find_res_dir("c4d")
    d = pd.read_csv(os.path.join(out, "results.csv"))
    a = pd.read_csv(os.path.join(sweep.find_res_dir("c4a"), "results.csv"))
    dev = {}
    for ch in (1, 16):
        s = setups(a, ch)
        for k, v in s.items():
            if k != "A0" and len(v):
                dev[(ch, k)] = gm((v / s["A0"].reindex(v.index)).groupby(level="trace_name").apply(gm))

    rows, cls_rows, pt_rows = [], [], []
    for ch in (1, 16):
        s = setups(d, ch)
        ref = s["A0"]
        for k, v in s.items():
            if k == "A0":
                continue
            r = (v / ref.reindex(v.index)).dropna()
            per_trace = r.groupby(level="trace_name").apply(gm)
            groups = per_trace.groupby(per_trace.index.map(world)).apply(gm)
            per_seed = r.groupby(level="seed").apply(lambda x: gm(x.groupby(level="trace_name").apply(gm)))
            mean = gm(groups)
            rows.append({"channels": ch, "setup": k, "traces": len(per_trace), "vs_ref": gm(per_trace),
                         "mean_over_groups": mean, "lock_step": groups.get("lock step"), "drift": groups.get("drift"),
                         "worst_trace": per_trace.min(), "worst_trace_name": per_trace.idxmin(),
                         "traces_lose_3pct": int((per_trace <= 0.97).sum()), "traces_win_3pct": int((per_trace >= 1.03).sum()),
                         "seed_std": float(per_seed.std()), "dev_stageA": dev.get((ch, k)),
                         "ADOPT": None if k == "Oracle" else bool(mean >= 1.02 and groups.min() >= 0.99
                                                                   and per_trace.min() >= 0.95 and (mean - 1) > per_seed.std())})
            for c, g in per_trace.groupby(per_trace.index.map(trace_class)):
                cls_rows.append({"channels": ch, "setup": k, "class": c, "vs_ref": gm(g)})
            for t, v2 in per_trace.items():
                pt_rows.append({"channels": ch, "setup": k, "trace": t, "vs_ref": v2})
    st = pd.DataFrame(rows)
    st.to_csv(os.path.join(out, "c4d_setups.csv"), index=False, float_format="%.4f")
    pd.DataFrame(cls_rows).to_csv(os.path.join(out, "c4d_by_class.csv"), index=False, float_format="%.4f")
    pd.DataFrame(pt_rows).to_csv(os.path.join(out, "c4d_per_trace.csv"), index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(st.round(4).to_string(index=False))
    print()
    print(pd.DataFrame(cls_rows).pivot_table(index=["channels", "class"], columns="setup", values="vs_ref").round(3).to_string())


if __name__ == "__main__":
    main()
