"""Stage C (C4c) summary: does region logic (layout or training) help? (run plan v3 sections 6-7)

  python analysis/c4c_regions.py
    reads  results/partC_row_predictors/c4c_stageC_regions/results.csv
    writes c4c_training.csv  each policy's -RA / -SEP vs the same policy shared, same layout
           c4c_layout.csv    R1 / R2 / R3 vs R0, same policy and training mode
           c4c_vs_ref.csv    every (layout, policy) vs the reference R0 + A0 shared, per group,
                             with the adoption-rule checks
           c4c_headroom.csv  max(Oracle, OraclePRE) vs A0 shared on the same layout

Ratios are paired (same trace, seed, channel count), geometric means over seeds then traces.
Groups (for the adoption rule): channels x schedule (serial / overlap). Adoption rule (fixed
before running): mean over groups >= +2%, no group below -1%, worst trace >= 0.95x, and the gain
larger than the seed-to-seed spread (std of the per-seed geomeans).
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import sweep  # noqa: E402

LAYOUT = {"KVX128": "R0", "RA128": "R1", "RPX128": "R2", "RPA128": "R3"}
BASE = {"PA0": "A0", "PA6_4_32": "A6", "PA1P_4_32": "A1P-32"}
MODE = {"": "shared", "-RA": "radaptive", "-SEP": "separate"}


def gm(x):
    x = np.asarray(x, dtype=float)
    return float(np.exp(np.log(x).mean())) if len(x) else np.nan


def split_policy(p):
    for suf in ("-RA", "-SEP"):
        if p.endswith(suf):
            return BASE.get(p[:-len(suf)], p[:-len(suf)]), MODE[suf]
    return BASE.get(p, p), "shared"


def agg(r):
    """Per-job ratios (index trace, seed, ...) -> geomean over seeds, then traces."""
    return gm(r.groupby(level="trace_name").apply(gm))


def main():
    out = sweep.find_res_dir("c4c")
    d = pd.read_csv(os.path.join(out, "results.csv"))
    d["layout"] = d.mapper.map(LAYOUT)
    d["schedule"] = np.where(d.trace_name.str.endswith("_overlap"), "overlap", "serial")
    d["kv_order"] = d.trace_name.str.split("_").str[1]
    pol = d.policy.map(split_policy)
    d["base"], d["mode"] = pol.str[0], pol.str[1]
    bw = d.set_index(["trace_name", "seed", "channels", "layout", "policy"]).bw_MBps

    def ratio(num_layout, num_pol, den_layout, den_pol, ch):
        a = bw.xs((ch, num_layout, num_pol), level=("channels", "layout", "policy"))
        b = bw.xs((ch, den_layout, den_pol), level=("channels", "layout", "policy"))
        return (a / b.reindex(a.index)).dropna()

    pd.set_option("display.width", 220)
    combos = d[["channels", "layout"]].drop_duplicates().sort_values(["channels", "layout"]).values.tolist()
    bases = [p for p in ("PA0", "PA6_4_32", "PA1P_4_32")]

    # 1. Training mode vs shared, same policy and layout
    rows = []
    for ch, lay in combos:
        for b in bases:
            for suf in ("-RA", "-SEP"):
                r = ratio(lay, b + suf, lay, b, ch)
                rows.append({"channels": ch, "layout": lay, "policy": BASE[b], "mode": MODE[suf],
                             "vs_shared": agg(r), "worst_trace": r.groupby(level="trace_name").apply(gm).min()})
    tr = pd.DataFrame(rows)
    tr.to_csv(os.path.join(out, "c4c_training.csv"), index=False, float_format="%.4f")
    print("=== 1. training mode vs shared (same policy, same layout): geomean")
    print(tr.pivot_table(index=["policy", "mode"], columns=["channels", "layout"], values="vs_shared").round(3).to_string())

    # 2. Layout vs R0, same policy and mode
    rows = []
    for ch, lay in combos:
        if lay == "R0":
            continue
        for p in d.policy.unique():
            if p.startswith("Oracle"):
                continue
            r = ratio(lay, p, "R0", p, ch)
            b, m = split_policy(p)
            rows.append({"channels": ch, "layout": lay, "policy": b, "mode": m, "vs_R0": agg(r)})
    lt = pd.DataFrame(rows)
    lt.to_csv(os.path.join(out, "c4c_layout.csv"), index=False, float_format="%.4f")
    print("\n=== 2. layout vs R0 (same policy and mode): geomean")
    print(lt.pivot_table(index=["policy", "mode"], columns=["channels", "layout"], values="vs_R0").round(3).to_string())

    # 3. Every (layout, policy) vs the reference R0 + A0 shared; adoption rule per group
    rows = []
    for ch, lay in combos:
        for p in d.policy.unique():
            if p.startswith("Oracle"):
                continue
            r = ratio(lay, p, "R0", "PA0", ch)
            b, m = split_policy(p)
            for sched in ("serial", "overlap"):
                rs = r[r.index.get_level_values("trace_name").str.endswith(sched)]
                if len(rs) == 0:
                    continue
                per_seed = rs.groupby(level="seed").apply(lambda x: agg(x))
                rows.append({"channels": ch, "layout": lay, "policy": b, "mode": m, "schedule": sched,
                             "group": f"{ch}ch {sched}", "vs_ref": agg(rs),
                             "worst_trace": rs.groupby(level="trace_name").apply(gm).min(),
                             "seed_std": float(per_seed.std())})
    vr = pd.DataFrame(rows)
    vr.to_csv(os.path.join(out, "c4c_vs_ref.csv"), index=False, float_format="%.4f")
    print("\n=== 3. vs reference (R0 + A0 shared): geomean per group")
    print(vr.pivot_table(index=["layout", "policy", "mode"], columns="group", values="vs_ref").round(3).to_string())

    # Adoption check on the configurations that exist at both channel counts (R0, R1),
    # over the four groups; R2 / R3 (16 ch, split traces only) reported per group above.
    full = vr[vr.layout.isin(["R0", "R1"])]
    rule = []
    for (lay, b, m), g in full.groupby(["layout", "policy", "mode"]):
        mean = gm(g.vs_ref)
        rule.append({"layout": lay, "policy": b, "mode": m, "mean_over_groups": mean,
                     "worst_group": g.vs_ref.min(), "worst_trace": g.worst_trace.min(),
                     "max_seed_std": g.seed_std.max(),
                     "ADOPT": bool(mean >= 1.02 and g.vs_ref.min() >= 0.99 and g.worst_trace.min() >= 0.95
                                   and (mean - 1) > g.seed_std.max())})
    rule = pd.DataFrame(rule).sort_values("mean_over_groups", ascending=False)
    rule.to_csv(os.path.join(out, "c4c_adoption.csv"), index=False, float_format="%.4f")
    print("\n=== adoption rule (R0 / R1, four groups)")
    print(rule.round(4).to_string(index=False))

    # 4. Headroom
    rows = []
    for ch, lay in combos:
        a = ratio(lay, "Oracle", lay, "PA0", ch)
        b = ratio(lay, "OraclePRE", lay, "PA0", ch)
        h = pd.concat([a, b], axis=1).max(axis=1)
        for t, g in h.groupby(level="trace_name"):
            rows.append({"channels": ch, "layout": lay, "trace": t, "headroom": gm(g)})
    hr = pd.DataFrame(rows)
    hr.to_csv(os.path.join(out, "c4c_headroom.csv"), index=False, float_format="%.4f")
    print("\n=== 4. headroom: oracle vs A0 shared, same layout")
    print(hr.pivot_table(index="trace", columns=["channels", "layout"], values="headroom").round(3).to_string())


if __name__ == "__main__":
    main()
