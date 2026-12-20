"""C0: does AdaptiveCAP with cap_lo = cap_hi = 4 reproduce ClosedCAP4 exactly?

  python c0_cap4_check.py  -> results/partC_row_predictors/c0_cap4_equivalence_check/c0_check.csv

For every (trace, seed, mapper, channels) pair, compares Adaptive4_4 with ClosedCAP4
on row hits, misses, conflicts, cycles, bandwidth and mean read latency. PASS means
every pair is identical (exact match on the integer counters and cycles).
"""
import os
import sys

import pandas as pd

from common import load, res_dir

RES = res_dir("c0")
KEY = ["trace_name", "seed", "mapper", "channels"]
EXACT = ["row_hits", "row_misses", "row_conflicts", "cycles"]
CLOSE = ["bw_MBps", "avg_read_lat_cyc"]


def main():
    df = load("c0")
    a = df[df.policy == "ClosedCAP4"].set_index(KEY)
    b = df[df.policy == "Adaptive4_4"].set_index(KEY)
    common = a.index.intersection(b.index)
    out = pd.DataFrame(index=common)
    for c in EXACT:
        out[f"d_{c}"] = b.loc[common, c].astype(int) - a.loc[common, c].astype(int)
    for c in CLOSE:
        out[f"rel_{c}"] = b.loc[common, c] / a.loc[common, c] - 1
    out = out.reset_index()
    out.to_csv(os.path.join(RES, "c0_check.csv"), index=False)
    bad = out[(out[[f"d_{c}" for c in EXACT]] != 0).any(axis=1) | (out[[f"rel_{c}" for c in CLOSE]].abs() > 1e-9).any(axis=1)]
    print(f"pairs compared: {len(common)} (CAP4 runs {len(a)}, Adaptive4_4 runs {len(b)})")
    print(f"pairs that differ: {len(bad)}")
    if len(bad):
        print(bad.head(20).to_string(index=False))
    print("C0", "PASS" if len(bad) == 0 and len(common) == len(a) == len(b) else "FAIL")
    sys.exit(0 if len(bad) == 0 else 1)


if __name__ == "__main__":
    main()
