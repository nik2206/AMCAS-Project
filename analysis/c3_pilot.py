"""C3 pilot + gate summary (Part C, Phase 3) and the cap-ceiling diagnostic.

  python analysis/c3_pilot.py
    reads  results/partC_row_predictors/c3_pilot_gate/results.csv   (configs/c3_pilot.yaml)
    writes c3_gate.csv   (bandwidth vs A0 per policy; headroom = max(Oracle, OraclePRE) / A0)
           c3_cap_ceiling_diag.csv  (extra runs, not in results.csv: Open, CAP16/32/64,
                                     A0 and A1 with the ladder 4..64, vs A0)
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sim"))
import sweep, pandas as pd
from concurrent.futures import ProcessPoolExecutor
TR = ["a2_b16_scattered_whole", "a2_b16_scattered_per_head", "a5_serial_B16_ctx1K_dr02", "a3_B4_whole"]
POL = ["PA0", "Open", "ClosedCAP16", "ClosedCAP32", "ClosedCAP64", "PA0_4_64", "PA1_4_64", "Oracle"]
def run(a):
    t, pol = a
    base = sweep.trace_path("c3", t, 33, 32)
    return a, sweep.run_sim(sweep.remapped(base, "KVX128", 1), "hbm3", "KVX128", pol, 1)
OUT = sweep.find_res_dir("c3")
d = pd.read_csv(os.path.join(OUT, "results.csv"))
p = d.pivot(index="trace_name", columns="policy", values="bw_MBps")
ORDER = ["ClosedCAP4", "PA0", "PA0_2_16", "PA1", "PA1_2_16", "PA1_4_32", "PA1_2_32", "PA2R", "PA1P_4_32", "PA1N_4_32",
         "PA3_4_32", "PA4_4_32", "PA5_4_32", "PA6_4_32", "PA7_4_32", "PA3N_4_32", "PA7N_4_32", "Oracle", "OraclePRE"]
g = p[ORDER].div(p["PA0"], axis=0)
g["headroom"] = g[["Oracle", "OraclePRE"]].max(axis=1)
g["gate_3pct"] = g.headroom >= 1.03
g.round(4).to_csv(os.path.join(OUT, "c3_gate.csv"))
print(g.round(3).to_string())
print("GATE:", "PASS (>= 3% on some trace)" if g.gate_3pct.any() else "FAIL (< 3% everywhere)")

with ProcessPoolExecutor(16) as ex:
    res = dict(ex.map(run, [(t, p) for t in TR for p in POL]))
rows = []
for t in TR:
    a0 = res[(t, "PA0")]["bw_MBps"]
    rows.append({"trace": t, **{p: round(res[(t, p)]["bw_MBps"] / a0, 3) for p in POL}})
    rows.append({"trace": t + " acc/act", **{p: round(res[(t, p)]["acc_per_act"], 1) for p in POL}})
diag = pd.DataFrame(rows).set_index("trace")
diag.to_csv(os.path.join(OUT, "c3_cap_ceiling_diag.csv"))
print(diag.to_string())
